"""Single entry point for the three experiments."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
for v in ('CPSO_BIND','CPSO_STATIC','CPSO_THREADPOOL_CHUNK','CPSO_SERIAL_LIBRARY'):
    os.environ.pop(v,None)


def run(*args):
    subprocess.run(list(map(str,args)),check=True)


def module(name,*args):
    run(sys.executable,'-m','python.'+name,*args)


def build():
    run('cmake','-S','.','-B','build','-DCMAKE_BUILD_TYPE=Release')
    run('cmake','--build','build','--parallel','4')


def dt(profile):
    from python.core.common import freeze,read,prepare
    from python.study1.design import protocol
    from python.study1.sensitivity import run as phase
    root=Path('results/dt')/profile
    design=protocol(profile)
    prepare(root,design)
    for key in ('selection','holdout'):
        phase(root,design,key)
    for stage in ('screen','ablation'):
        module('study1.adaptation',stage,'--profile','smoke' if profile=='smoke' else 'pilot',
               '--output',root/'adaptation')
    result=read(root/'01_dt/selection/frozen.json')
    freeze(root/'selected_config.json',dict(dt=result['dt'],profile=profile,adaptation='fixed'))
    if profile=='paper' and result['dt']!=read(Path('configs/study1.json'))['dt']:
        sys.exit('Study I reference changed. Review configs/study1.json before continuing.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='cmd',required=True)
    profiles=['smoke','pilot','paper']
    for name in ['dt','parallel','pso','analyze','plots','test','smoke']:
        p=subs.add_parser(name)
        if name in ['test','smoke']:
            continue
        if name in ['plots','analyze']:
            p.add_argument('folder',type=Path)
            continue
        p.add_argument('stage',nargs='?',default='smoke',choices=profiles+(['select','estimate'] if name=='parallel' else []))
        if name=='parallel':
            p.add_argument('--profile',choices=profiles,default='pilot')
            p.add_argument('--max-p',type=int,default=2)
            p.add_argument('--schedule',choices=['static','dynamic'],default='dynamic')
            p.add_argument('--chunk',type=int,default=1)
            for flag in ['bind','dense','plan']:
                p.add_argument('--'+flag,action='store_true')
        if name=='pso':
            p.add_argument('--hybrid512', choices=['fixed','select','selected'])
            p.add_argument('--suite',nargs='+',choices=['inverse','native','bbob','cec'])
    a=parser.parse_args()
    if a.cmd in ('plots','analyze'):
        if (a.folder/'manifest.json').exists():
            module('study2.analyze',a.folder,*(['--plots-only'] if a.cmd=='plots' else []))
        elif (a.folder/'01_dt').exists():
            from python.plotting.dt import dt_figures
            for key in ('selection','holdout'):
                dt_figures(a.folder,json.loads((a.folder/'protocol.json').read_text()),key)
        else:
            from python.study3.run import replay
            replay(a.folder)
        return
    if a.cmd=='parallel':
        profile=a.profile if a.stage in ['select','estimate'] else a.stage
        path=Path('results/parallel')/profile
        args=['--max-p',a.max_p,'--schedule',a.schedule,'--chunk',a.chunk]+[
            '--'+k for k in ['bind','dense','plan'] if getattr(a,k)]
        if a.plan:
            module('study2.run',profile,path,*args)
            return
        if a.stage=='estimate':
            from python.study2.estimate import estimate
            return estimate(path)
    build()
    if a.cmd=='test':
        run('ctest','--test-dir','build','--output-on-failure')
        run(sys.executable,'-m','unittest','discover','-s','tests','-p','check*.py')
        return
    if a.cmd=='dt':
        return dt(a.stage)
    if a.cmd=='smoke':
        dt('smoke')
        path=Path('results/parallel/smoke')
        with open('results/rk4.csv','w') as stream:
            subprocess.run(['build/convergence'],stdout=stream,check=True)
        module('study2.run','smoke',path,'--max-p',2)
        module('study2.analyze',path)
        module('study2.select',path)
        module('study3.run','smoke','inverse','native')
    if a.cmd=='parallel':
        if a.stage=='select':
            return module('study2.select',path)
        with open('results/rk4.csv','w') as stream:
            subprocess.run(['build/convergence'],stdout=stream,check=True)
        module('study2.run',profile,path,*args)
        module('study2.analyze',path)
    if a.cmd=='pso':
        suites=a.suite or (['inverse','native','bbob','cec'] if a.stage=='paper' else ['inverse','native'])
        if a.hybrid512:
            if a.hybrid512 == 'select' and (a.stage != 'paper' or a.suite):
                parser.error('Use pso paper --hybrid512 select without --suite')
            return module('study3.hybrid512',a.stage,a.hybrid512,*suites)
        module('study3.run',a.stage,*suites)


if __name__=='__main__':
    Path('results').mkdir(exist_ok=True)
    with open('results/.lock','a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            main()
        except BlockingIOError:
            sys.exit('Another campaign is already running.')
        except subprocess.CalledProcessError as e:
            sys.exit(e.returncode)
