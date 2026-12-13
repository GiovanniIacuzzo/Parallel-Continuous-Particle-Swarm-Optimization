"""Standard-library orchestration. One file per complete randomized paired block."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = 'backend p seconds eval prop social init fused work fe best'.split()
GRAPHS = ['Global','Ring','Grid','Wheel','Random4','SmallWorld','ScaleFree','Random8']


def design(profile, limit, dense=False):
    tiny = profile == 'smoke'
    full = profile == 'paper'
    seeds, sessions = {'smoke':(2,1),'pilot':(5,1),'paper':(30,2)}[profile]
    start = {'smoke':11000,'pilot':22000,'paper':33000}[profile]
    dims = [30,100] if full else [8 if tiny else 100]
    steps = 16 if tiny else 512
    it = 3 if tiny else (127 if full else 31)
    cells = []
    for d in dims:
        for n in ([64,128,256,512] if full else [64,128]):
            cells.append(('strong',n,d,steps,it,0,limit))
        # One weak series per seed/session. Never use a different N as serial baseline.
        for p in (range(1,limit+1) if dense else [2**i for i in range(limit.bit_length())]):
            cells.append(('weak',32*p,d,steps,it,0,p))
        for k in ([16,64,256,512,1024,2048] if full else [16,32] if tiny else [16,512]):
            cells.append(('cost',64,d,k,it,0,limit))
        for k in (16,steps) if not tiny else (16,):
            cells.append(('profile',64,d,k,it,0,limit))
        for g in range(8):
            cells.append(('graphs',64,d,steps,it,g,limit))
        if full:
            cells.append(('confirm',64,d,512,511,0,limit))
    jobs = []
    for session in range(sessions):
        block = [dict(zip('suite n d k it graph limit seed session'.split(),(*cell,seed,session)))
                 for cell,seed in itertools.product(cells, range(start,start+seeds))]
        random.Random(8401+session).shuffle(block)
        jobs.extend(block)
    return jobs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind(p):
    sockets = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        root = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        socket = int((root/'physical_package_id').read_text())
        core = int((root/'core_id').read_text())
        sockets.setdefault(socket,{}).setdefault(core,cpu)
    cpus = list(max(sockets.values(),key=len).values())[:p]
    if len(cpus) < p:
        raise SystemExit('Not enough physical cores on one socket')
    os.sched_setaffinity(0,cpus)
    return cpus


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('profile',choices=['smoke','pilot','paper'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('--max-p',type=int,choices=[1,2,4,8,16,32,64],default=4)
    parser.add_argument('--bind',action='store_true')
    parser.add_argument('--dense',action='store_true')
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--schedule',choices=['dynamic','static'],default='dynamic')
    parser.add_argument('--chunk',type=int,default=1)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--index',type=int,default=0)
    a = parser.parse_args()
    if not 0 <= a.index < a.shards or not 1 <= a.chunk <= 32:
        parser.error('Invalid shard or chunk')
    jobs = design(a.profile,a.max_p,a.dense)
    print(len(jobs),'blocks,',sum(4 if j['suite']=='weak' else 1+3*(a.max_p if a.dense else a.max_p.bit_length())
                                 for j in jobs),'measured executions',flush=True)
    if a.plan:
        return
    env = os.environ.copy()
    for key in ['CPSO_STATIC','CPSO_BIND','CPSO_DENSE']:
        env.pop(key,None)
    if a.dense:
        env['CPSO_DENSE']='1'
    if a.schedule == 'static':
        env['CPSO_STATIC']='1'
    if a.bind:
        env['CPSO_BIND']='1'
    env['CPSO_THREADPOOL_CHUNK']=str(a.chunk)
    cpus = bind(a.max_p) if a.bind else []
    folder = a.folder
    folder.mkdir(exist_ok=True,parents=True)
    build = ROOT/'build'
    model = platform.processor()
    if Path('/proc/cpuinfo').exists():
        model = next((x for x in Path('/proc/cpuinfo').read_text().splitlines()
                      if x.startswith('model name')),model)
    binaries = ['scaling','profile']
    manifest = dict(profile=a.profile,dense=a.dense,max_p=a.max_p,schedule=a.schedule,chunk=a.chunk,
                    bind=a.bind,model=model,platform=platform.system(),dt=0.38125,
                    compiler=(build/'compiler.txt').read_text(),jobs=jobs,
                    hashes={x:digest(build/x) for x in binaries}|{'runner':digest(Path(__file__))})
    path = folder/'manifest.json'
    temp = folder/f'manifest-{os.getpid()}-{platform.node()}.tmp'
    temp.write_text(json.dumps(manifest,indent=2))
    try:
        os.link(temp,path)
    except FileExistsError:
        if json.loads(path.read_text()) != manifest:
            raise SystemExit('Changed protocol, hardware or executable. Use a new folder.')
    finally:
        temp.unlink()
    for idx,j in enumerate(jobs):
        # Keep every weak series on one array task (including its 1-worker reference).
        shard_key = j['seed'] + 197*j['session'] + 41*j['d'] if j['suite']=='weak' else idx
        if shard_key % a.shards != a.index:
            continue
        out = folder/f'{idx:06d}.json'
        if out.exists():
            continue
        exe = 'profile' if j['suite']=='profile' else 'scaling'
        args = [j[x] for x in ('n','d','k','it','seed','graph','limit')]
        args.append(int(j['suite']=='weak'))
        args.append(840000+idx)
        output = subprocess.check_output([str(build/exe),*map(str,args)],env=env,text=True)
        rows = list(csv.DictReader(output.splitlines(),fieldnames=FIELDS))
        record = dict(job=j,rows=rows,host=platform.node(),cpus=cpus,time=time.time(),
                      slurm=os.getenv('SLURM_JOB_ID'),kernel=platform.release())
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(record))
        tmp.replace(out)
        print(idx,j['suite'],j['seed'],flush=True)


if __name__ == '__main__':
    main()
