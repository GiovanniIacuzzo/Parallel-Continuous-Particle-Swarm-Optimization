"""Paired dispatcher test, using development seeds outside paper and pilot."""
import argparse
import csv
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from python.study2.run import bind, config, FIELDS

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-p',type=int,default=8)
    parser.add_argument('--repeats',type=int,default=4)
    parser.add_argument('--bind',action='store_true')
    parser.add_argument('--reference',default='build-reference/scaling')
    parser.add_argument('--bulk',default='build/scaling')
    parser.add_argument('--output',default='results/compare-pool.csv')
    args=parser.parse_args()
    if args.repeats<2 or args.max_p<2 or args.repeats%2:
        parser.error('Use at least two workers and an even number of repetitions')
    if args.bind:
        bind(args.max_p)
    env=os.environ.copy()
    for key in list(env):
        if key.startswith('CPSO_'):
            env.pop(key)
    if args.bind:
        env['CPSO_BIND']='1'
    ps=sorted({1,args.max_p//2,args.max_p})
    env.update(CPSO_GRID=' '.join(map(str,ps)),CPSO_DT=str(config(1)['dt']),CPSO_THREADPOOL_CHUNK='1')
    out=Path(args.output)
    out.parent.mkdir(exist_ok=True,parents=True)
    records={}
    with out.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['n','k','seed','backend','p','reference_s','bulk_s','reference_over_bulk'])
        for i in range(args.repeats):
            for n,k in [(64,16),(64,512),(128,512),(256,512),(512,512)]:
                seed=91000+i
                runs={}
                for name in (['reference','bulk'] if i%2==0 else ['bulk','reference']):
                    cmd=[str(Path(getattr(args,name)).resolve()),n,100,k,7,seed,0,args.max_p,0,83000+i]
                    raw=subprocess.check_output(list(map(str,cmd)),text=True,env=env)
                    rows=list(csv.DictReader(raw.splitlines(),fieldnames=FIELDS))
                    runs[name]={(r['backend'],int(r['p'])):r for r in rows}
                if runs['bulk'].keys()!=runs['reference'].keys():
                    raise RuntimeError('Inconsistent comparison grid')
                for key,a in runs['reference'].items():
                    b=runs['bulk'][key]
                    if (a['best'],a['fe'])!=(b['best'],b['fe']):
                        raise RuntimeError('Numerical mismatch')
                    ratio=float(a['seconds'])/float(b['seconds'])
                    writer.writerow([n,k,seed,*key,a['seconds'],b['seconds'],ratio])
                    records.setdefault((n,k,*key),[]).append(math.log(ratio))
                f.flush()
                print('Complete',seed,n,k,flush=True)
    print('CSV:',out)
    print('N K backend p reference/bulk (>1 means faster with bulk)')
    for key,logs in sorted(records.items()):
        if key[-1]==args.max_p:
            print(*key,round(math.exp(statistics.mean(logs)),3))

    values=[statistics.mean(records[(n,512,'fused',args.max_p)]) for n in (64,128,256,512)]
    overall=math.exp(statistics.mean(values))
    worst=math.exp(min(values))
    print(f'Fused K=512 geometric ratio {overall:.4f}, minimum across N {worst:.4f}')
    print('Pass preliminary time criterion:',overall>1.05 and worst>=1/1.05)
    print('No automatic build change. Review replicates and other backends before deciding.')

if __name__=='__main__':
    main()
