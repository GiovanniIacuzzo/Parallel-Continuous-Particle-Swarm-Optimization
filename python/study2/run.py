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

ROOT = Path(__file__).resolve().parents[2]
FIELDS = 'backend p seconds eval prop social init fused work fe best'.split()
GRAPHS = ['Global','Ring','Grid','Wheel','Random4','SmallWorld','ScaleFree','Random8']


def config(i):
    return json.loads((ROOT/f'configs/study{i}.json').read_text())


def grid(limit,dense=False):
    return list(range(1,limit+1)) if dense else sorted({limit,*[x for x in config(2)['workers'] if x<=limit]})


def points(j,workers,dense=False):
    if j['suite'].startswith('weak'):
        return [j['limit']]
    if j['suite'] in ('graphs','profile','confirm') and not dense:
        return [w for w in workers if (w & (w-1))==0 or w==workers[-1]]
    return workers


def design(profile, limit, dense=False):
    cfg=config(2)
    tiny = profile == 'smoke'
    full = profile == 'paper'
    seeds, sessions = {'smoke':(2,1),'pilot':(5,1),'paper':(cfg['paper_seeds'],cfg['sessions'])}[profile]
    start = {'smoke':11000,'pilot':22000,'paper':33000}[profile]
    dims = cfg['dimensions'] if full else [8 if tiny else 100]
    steps = 16 if tiny else 512
    it = 3 if tiny else (cfg['iterations'] if full else 31)
    cells = []
    for d in dims:
        for n in (cfg['strong'] if full else [64,128]):
            cells.append(('strong',n,d,steps,it,0,limit))
        # One weak series per seed/session. Never use a different N as serial baseline.
        for ratio in cfg['weak_per_worker']:
            for p in grid(limit,dense):
                cells.append((f'weak{ratio}',ratio*p,d,steps,it,0,p))
        for k in (cfg['cost'] if full else [16,32] if tiny else [16,512]):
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
    if not hasattr(os,"sched_getaffinity") or not Path("/sys/devices/system/cpu/cpu0/topology/core_id").exists():
        raise SystemExit("Binding requires Linux and readable sysfs CPU topology")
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
    parser.add_argument('--max-p',type=int,choices=range(1,65),default=4)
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
    print(len(jobs),'blocks,',sum(1+3*len(points(j,grid(a.max_p,a.dense),a.dense))
                                 for j in jobs),'measured executions',flush=True)
    if a.plan:
        return
    ref=config(1)
    if a.profile=='paper':
        report=ROOT/'results/dt/paper/selected_config.json'
        if report.exists() and json.loads(report.read_text())['dt']!=ref['dt']:
            raise ValueError('Paper dt differs from the frozen reference')
    env = os.environ.copy()
    env['CPSO_DT']=str(ref['dt'])
    env['CPSO_GRID']=' '.join(map(str,grid(a.max_p,a.dense)))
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
                    bind=a.bind,model=model,platform=platform.system(),dt=ref["dt"],reference=ref,grid=grid(a.max_p,a.dense),config=config(2),
                    source={str(f.relative_to(ROOT)):digest(f) for f in sorted((ROOT/'cpp').rglob('*')) if f.is_file()},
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
        shard_key = j['seed'] + 197*j['session'] + 41*j['d'] if j['suite'].startswith('weak') else idx
        if shard_key % a.shards != a.index:
            continue
        out = folder/f'{idx:06d}.json'
        if out.exists():
            continue
        exe = 'profile' if j['suite']=='profile' else 'scaling'
        args = [j[x] for x in ('n','d','k','it','seed','graph','limit')]
        args.append(int(j['suite'].startswith('weak')))
        args.append(840000+idx)
        env['CPSO_GRID']=' '.join(map(str,points(j,manifest['grid'],a.dense)))
        env.pop('CPSO_HISTORY',None)
        if j['suite']=='graphs':
            env['CPSO_HISTORY']='1'
        start=time.perf_counter()
        proc=subprocess.run([str(build/exe),*map(str,args)],env=env,text=True,capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        output=proc.stdout
        log=proc.stderr.splitlines()
        history=[]
        if j['suite']=='graphs':
            if not log or not log[0].startswith('history,'):
                raise ValueError('Missing graph trace')
            history=list(map(float,log.pop(0).split(',')[1:]))
        stats=list(csv.DictReader(log,fieldnames="backend p worker items busy idle".split()))
        rows = list(csv.DictReader(output.splitlines(),fieldnames=FIELDS))
        record = dict(history=history,activity=stats,wall=time.perf_counter()-start,job=j,rows=rows,host=platform.node(),cpus=cpus,time=time.time(),
                      slurm=os.getenv('SLURM_JOB_ID'),kernel=platform.release())
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(record))
        tmp.replace(out)
        print(idx,j['suite'],j['seed'],flush=True)


if __name__ == '__main__':
    main()
