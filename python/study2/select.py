"""Prespecified development stages. No test-suite results enter selection."""
import os
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from python.core.common import (provenance,TOPOS,freeze,prepare,read,cached_run,shuffled,
                                fingerprint,sha)
from python.study2.run import config,bind
from python.study3.study3_execution import run_job


def configure(policy,chunk):
    os.environ.pop('CPSO_STATIC',None)
    if policy=='static':
        os.environ['CPSO_STATIC']='1'
    os.environ['CPSO_THREADPOOL_CHUNK']=str(chunk)


def affinity(m):
    if m['bind']:
        bind(m['max_p'])
        os.environ['CPSO_BIND']='1'


def select(root):
    root=Path(root)
    m=read(root/'manifest.json')
    if m['reference']!=config(1) or m['config']!=config(2):
        raise ValueError('Different design')
    if not (root/'summary.csv').is_file():
        raise ValueError('Run analysis first')
    for i in range(len(m['jobs'])):
        if not (root/f'{i:06}.json').exists():
            raise ValueError('Incomplete study II')
    for file,h in m['source'].items():
        if sha(Path(file))!=h: raise ValueError('C++ source changed since scaling')
    if sha(Path('build/scaling'))!=m['hashes']['scaling']:
        raise ValueError('Scaling binary changed')
    affinity(m)
    out=root/'selection'
    tiny=m['profile']=='smoke'
    full=m['profile']=='paper'
    cfg=m['config']
    nseeds=cfg['selection_seeds'] if full else (1 if tiny else 2)
    fe=cfg['selection_fe'] if full else 3200
    d=6 if tiny else cfg["dimensions"][-1]
    prepare(out,dict(manifest=sha(root/'manifest.json'),summary=sha(root/'summary.csv'),
                     seeds=nseeds,fe=fe,dimension=d))
    ref=dict(dt=m['dt'],topology='global',coordinate=True,adaptation='fixed')
    start=dict(recipe=ref,population=100,batch=100)
    evidence=[]

    def assess(stage,candidates,performance=False):
        candidates=list(candidates)
        freeze(out/f'{stage}.json',candidates)
        problem=['inverse_diffusion'] if performance else ['inverse_diffusion','rastrigin','rosenbrock','ackley']
        tasks=itertools.product(range(len(candidates)),range(nseeds),problem)
        rows=[]
        for i,k,f in shuffled(tasks,851+stage):
            c=candidates[i]
            key=dict(function=f,seed=720000+100*stage+k,dimension=d,instance=0,
                     budget=(3200 if performance else fe),method='cpso_selected')
            if f!='inverse_diffusion':
                key.update(instance=801+k,variant='rotated')
            configure(c.get('schedule','dynamic'),c.get('chunk',1))
            method={'backend':'particle','workers':min(m['max_p'],4)}|c
            protocol=dict(stage='fe',suite='native',rk4_steps=16 if tiny else (512 if performance else 64),
                          methods={'cpso_selected':method})
            r=cached_run(out/f'step{stage}',key|dict(candidate=i),lambda:run_job(out,protocol,key))
            rows.append(dict(stage=stage,candidate=i,seed=k,function=f,seconds=r['elapsed'],
                             gap=r['value'],signature=fingerprint([[x[0],x[2]] for x in r['trace']])))
        frame=pd.DataFrame(rows)
        evidence.extend(rows)
        if stage==1:
            curves=[]
            for row in rows:
                curves.append(dict(topology=TOPOS[row['candidate']],function=row['function'],
                                   seed=row['seed'],gap=row['gap'],seconds=row['seconds']))
            pd.DataFrame(curves).to_csv(out/'topologies.csv',index=False)
        frame.to_csv(out/f'step{stage}.csv',index=False)
        if performance:
            if frame.groupby('seed').signature.nunique().max()!=1:
                raise RuntimeError('Different CPSO trajectory in performance selection')
            score=np.exp(np.log(frame.seconds).groupby(frame.candidate).mean())
            near=score[score<=score.min()*(1+cfg['tolerance'])]
            winner=min(near.index,key=lambda i:(candidates[i]['workers'],score[i],i))
        else:
            score=frame.groupby(['seed','function']).gap.rank().groupby(frame.candidate).mean()
            winner=score.idxmin()
        print('Selection',stage,len(rows),'runs, candidate',winner,flush=True)
        return candidates[winner]

    best=assess(1,[start|dict(recipe=ref|dict(topology=t)) for t in TOPOS])
    best=assess(2,[best|dict(population=n,batch=n//div) for n in cfg['population'] for div in [1,2]])
    best=assess(3,[best|dict(recipe=best['recipe']|dict(local_search=l,partial_restart=r,quadratic_local=q))
                   for l,r,q in [(False,False,False),(True,False,False),(False,True,False),
                                 (True,True,False),(True,True,True)]])
    # Sensitivity control only. Keep the confirmed dt unchanged.
    assess(4,[best,best|dict(recipe=best['recipe']|dict(dt=1.0))])
    best=assess(5,[best|dict(backend=b,workers=p,schedule='dynamic',chunk=1)
                   for b in ['particle','master','fused'] for p in m['grid']],True)
    best=assess(6,[best|dict(schedule='static',chunk=1)]+
                [best|dict(schedule='dynamic',chunk=c) for c in cfg['chunks']],True)
    pd.DataFrame(evidence).to_csv(out/'development.csv',index=False)
    frozen=dict(profile=m['profile'],reference=m['reference'],method=best,
                manifest=sha(root/'manifest.json'),development=sha(out/'development.csv'))
    freeze(out/'best_cpso.json',frozen)
    freeze(out/'seal.json',dict(sha256=fingerprint(frozen)))
    print(out/'best_cpso.json',best)


def load(root,profile):
    folder=root/'selection'
    frozen=read(folder/'best_cpso.json')
    if (frozen['profile']!=profile or frozen['reference']!=config(1) or
        frozen['manifest']!=sha(root/'manifest.json') or
        frozen['development']!=sha(folder/'development.csv') or
        fingerprint(frozen)!=read(folder/'seal.json')['sha256']):
        raise ValueError('Selection missing or changed. Use the same profile and frozen run.')
    m=read(root/'manifest.json')
    if m['profile']!=profile or m['config']!=config(2):
        raise ValueError('Study II specification mismatch')
    if read(folder/'provenance.json')!=provenance():
        raise ValueError('Selection build, sources or environment changed')
    affinity(m)
    method=frozen['method']
    if m['bind']:
        bind(method['workers'])
    configure(method['schedule'],method['chunk'])
    return frozen

if __name__=='__main__':
    import sys
    select(sys.argv[1])
