"""One fixed design for each suite. Resume only matching runs."""
import itertools
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
from python.core.common import ROOT,read,freeze,fingerprint,prepare,cached_run,shuffled
from python.study2.run import config
from python.study2.select import load
from .study3_execution import BASELINES,NATIVE_FUNCTIONS,run_job
from .study3_transforms import VARIANTS
from python.statistics.competition import summarize


def design(profile,suite,selection):
    tiny=profile=='smoke'
    full=profile=='paper'
    spec=config(3)
    cfg=spec[suite]
    method=selection['method'].copy()
    n=method['population']
    workers=method['workers']
    timed=suite=='inverse'
    if not timed:
        method.update(backend='particle',workers=1)
    methods={'cpso_selected':method}|{m:dict(recipe=None,population=n,workers=method['workers']) for m in BASELINES}
    cases=[]
    ns=cfg.get('seeds',1) if full else (1 if tiny or suite=='bbob' else 2)
    if suite=='bbob':
        for f,i in itertools.product(range(1,25) if full else [3],cfg['instances'] if full else [91]):
            cases.append(dict(function=f'f{f:02}',dimension=cfg['dimension'] if full else 5,instance=i))
    elif suite=='cec':
        for f in range(1,16) if full else [1]:
            cases.append(dict(function=f'f{f:02}',dimension=905 if f in (13,14) else 1000,instance=0))
    elif timed:
        cases=[dict(function='inverse_diffusion',dimension=d,instance=0)
               for d in (cfg['dimensions'] if full else [5 if tiny else 20])]
    else:
        for f,d,v in itertools.product(NATIVE_FUNCTIONS if full else ['rastrigin','rosenbrock'],
                                       cfg['dimensions'] if full else [5 if tiny else 20],VARIANTS):
            for i in ([0] if v=='original' else cfg['instances'] if full else [901]):
                cases.append(dict(function=f,dimension=d,variant=v,instance=i))
    budget=cfg['fe'] if full else (n*4 if tiny else 3200)
    if budget%n: raise ValueError('FE budget must cover complete sweeps')
    start={'smoke':810000,'pilot':920000,'paper':930000}[profile]
    pkg={'bbob':'coco-experiment','cec':'cec2013lsgo'}.get(suite)
    return dict(profile=profile,name=suite,stage='fe',suite=suite if pkg else 'native',
                package_version=version(pkg) if pkg else None,
                selection=selection,cases=cases,methods=methods,seeds=list(range(start,start+ns)),
                budget=budget,seconds=(cfg['seconds'] if full else [.05,.15] if tiny else [.5,1.]) if timed else [],
                time_cap_fe=(640000 if tiny else 12800000),schedule_iterations=1000,
                rk4_steps=(16 if tiny else cfg.get('steps',512)),targets=spec['targets'],
                tie=spec['practical_tie_log10'])


def jobs(p):
    for case,seed,method in itertools.product(p['cases'],p['seeds'],p['methods']):
        key=case|dict(seed=seed,method=method)
        yield key|dict(axis='fe',budget=p['budget'])
        if p['seconds']:
            yield key|dict(axis='time',budget=max(p['seconds']))


def process(folder,p,execute):
    rows=[]
    tasks=shuffled(jobs(p),728031)
    for i,key in enumerate(tasks,1):
        timed=key['axis']=='time'
        def compute():
            if not execute: raise ValueError('Missing cached run')
            return run_job(folder,p|dict(stage='time' if timed else 'fe'),key)
        result=cached_run(folder,key,compute)
        if timed:
            for t in p['seconds']:
                trace=[x for x in result['trace'] if x[1]<t]
                rows.append((key|dict(budget=t),dict(trace=trace,fe=trace[-1][0] if trace else 0,
                            value=trace[-1][2] if trace else None,optimum=result['optimum'],
                            elapsed=t,implementation=result['implementation'])))
        else:
            rows.append((key,result))
        if i%20==0 or i==len(tasks): print(folder,i,'/',len(tasks),flush=True)
    summarize(folder,p,rows)
    freeze(folder/'complete.json',dict(runs=len(tasks),observations=len(rows),protocol=fingerprint(p)))


def replay(folder):
    process(folder,read(folder/'protocol.json'),False)


def main(profile,suites):
    if not (Path('results/parallel')/profile/'selection/best_cpso.json').exists():
        sys.exit(f'Run parallel {profile} then parallel select --profile {profile} first.')
    selection=load(Path('results/parallel')/profile,profile)
    for name in suites:
        p=design(profile,name,selection)
        folder=Path('results/pso')/profile/name
        prepare(folder,p)
        if name=='cec' and profile=='paper':
            for n in (13,14):
                subprocess.run([sys.executable,ROOT/'python/study3/probe_cec905.py',str(n)],check=True)
        process(folder,p,True)


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
