"""Paired effects conditional on the fixed suite. Failures stay in the denominator."""
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare
from python.core.common import paired_effect,holm
from python.study3.study3_execution import BASELINES
from python.plotting.competition import draw

C='cpso_selected'
KEY=['axis','budget','function','dimension','variant','instance','seed']


def aggregate(frame,metric):
    # Equal weight to instances within each variant, then variants within dimensions.
    z=frame.groupby(KEY[:-1]+['method'])[metric].mean()
    for col in ('instance','variant'):
        z=z.groupby([k for k in z.index.names if k!=col]).mean()
    return z.unstack('method')


def summarize(folder,p,records):
    out=folder/'analysis'
    out.mkdir(exist_ok=True)
    rows=[];hits=[]
    for key,r in records:
        base={'variant':'original'}|key
        gap=max(1e-12,r['value']-r['optimum']) if r['fe'] else np.inf
        rows.append(base|dict(fe=r['fe'],seconds=r['elapsed'],log_gap=np.log10(gap),
                             missing=not r['fe'],implementation=r['implementation']))
        for target in p['targets']:
            hit=next((x for x in r['trace'] if x[2]-r['optimum']<=target),None)
            timed=key['axis']=='time'
            cost=(hit[1] if timed else hit[0]) if hit else key['budget']
            hits.append(base|dict(target=target,success=int(hit is not None),cost=cost))
    df=pd.DataFrame(rows)
    groups=df.groupby(KEY)
    if df.duplicated(KEY+['method']).any() or not groups.size().eq(11).all():
        raise ValueError('Incomplete paired comparison')
    df['rank']=groups.log_gap.rank(method='average')
    df.to_csv(out/'measurements.csv',index=False)
    ranks=aggregate(df,'rank')
    ranks.groupby(['axis','budget']).mean().to_csv(out/'leaderboard.csv')
    scores=aggregate(df,'log_gap')
    scores.to_csv(out/'scores_by_dimension.csv')
    targets=pd.DataFrame(hits)
    targets.to_csv(out/'target_hits.csv',index=False)
    ert=targets.groupby(KEY[:-1]+['target','method']).agg(runs=('success','size'),
        successes=('success','sum'),total=('cost','sum')).reset_index()
    ert['rate']=ert.successes/ert.runs
    ert['ert']=np.where(ert.successes>0,ert.total/ert.successes,np.inf)
    ert['core_seconds']=np.where(ert.axis=='time',ert.ert*p['methods'][C]['workers'],np.nan)
    ert.to_csv(out/'ert.csv',index=False)
    effects=[];omnibus=[];wins=[]
    for (axis,budget),matrix in scores.groupby(level=['axis','budget']):
        # Collapse dimensions within function before inference.
        x=matrix.groupby(level='function').mean()
        valid=x.replace([np.inf,-np.inf],np.nan).dropna()
        if len(valid)>=3 and valid.nunique(axis=1).max()>1:
            test=friedmanchisquare(*valid.to_numpy().T)
            omnibus.append(dict(axis=axis,budget=budget,n=len(valid),stat=test.statistic,p=test.pvalue))
        local=[]
        for m in BASELINES:
            diff=(x[C]-x[m]).where(x[C]!=x[m],0)
            for func,v in diff.items():
                status='W' if v < -p['tie'] else 'L' if v>p['tie'] else 'T'
                if not np.isfinite(x.loc[func,C]) and not np.isfinite(x.loc[func,m]):status='NA'
                wins.append(dict(axis=axis,budget=budget,opponent=m,function=func,delta=v,outcome=status))
            eligible=diff[np.isfinite(diff) & np.isfinite(x[C]) & np.isfinite(x[m])]
            if len(eligible)>=3:
                local.append(dict(axis=axis,budget=budget,opponent=m,**paired_effect(eligible.to_numpy())))
        for rec,adj in zip(local,holm([r['p'] for r in local])):
            effects.append(rec|dict(p_holm=adj))
    pd.DataFrame(effects,columns='axis budget opponent effect lo hi p p_holm rank_biserial n_pairs wins ties losses'.split()).to_csv(out/'paired.csv',index=False)
    pd.DataFrame(omnibus,columns=['axis','budget','n','stat','p']).to_csv(out/'friedman.csv',index=False)
    # Conditional inference on the single inverse problem, separately for each D.
    conditional=[]
    if p['name']=='inverse':
        for (axis,budget,d),group in df.groupby(['axis','budget','dimension']):
            paired=group.pivot(index='seed',columns='method',values='log_gap')
            if len(paired)<3 or not np.isfinite(paired.to_numpy()).all():
                continue
            tests=[dict(axis=axis,budget=budget,d=d,opponent=m,**paired_effect((paired[C]-paired[m]).to_numpy()))
                   for m in BASELINES]
            for test,adj in zip(tests,holm([t['p'] for t in tests])):
                conditional.append(test|dict(p_holm=adj))
        pd.DataFrame(conditional,columns='axis budget d opponent effect lo hi p p_holm rank_biserial n_pairs wins ties losses'.split()).to_csv(out/'paired_inverse.csv',index=False)
    detail=pd.DataFrame(wins)
    detail.to_csv(out/'by_function.csv',index=False)
    detail.groupby(['axis','budget','opponent']).outcome.value_counts().unstack(fill_value=0).reindex(
        columns=['W','T','L','NA'],fill_value=0).to_csv(out/'challenges.csv')
    a=ert.pivot(index=KEY[:-1]+['target'],columns='method',values='ert')
    challenges=[]
    for m in BASELINES:
        status=np.select([a[C]<a[m],a[C]>a[m],np.isfinite(a[C])],['W','L','T'],default='NA')
        challenges.append(a.reset_index()[['axis','budget','target']].assign(opponent=m,status=status))
    pd.concat(challenges).groupby(['axis','budget','target','opponent']).status.value_counts().unstack(fill_value=0).to_csv(out/'target_challenges.csv')
    draw(folder,df,targets,detail,a)
