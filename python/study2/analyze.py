"""Reconstruct paired estimates only from a complete campaign."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

KEY = ['suite','d','n','k','it','graph','seed','session']
BACKENDS = ['particle','master','fused']
LABELS = ['Particle-parallel','Master–slave','Fused']
COLORS = ['#1f5b85','#c4452d','#26847d','#8c64a4']
PHASES = ['init','social','prop','eval','fused','other']


def collect(folder, m):
    from python.study2.run import design,points
    jobs = design(m['profile'],m['max_p'],m['dense'])
    if jobs != m['jobs']:
        raise ValueError('Design mismatch')
    histories=[]
    activities=[]
    rows = []
    for i,j in enumerate(jobs):
        path = folder/f'{i:06d}.json'
        if not path.exists():
            raise ValueError(f'Incomplete campaign. Missing {path}')
        data = json.loads(path.read_text())
        workers=points(j,m['grid'],m['dense'])
        if j['suite']=='profile' and len(data['activity'])!=sum(workers)*len(BACKENDS):
            raise ValueError('Missing worker activity')
        for item in data['activity']:
            activities.append(dict(**j,**item,block=i))
        expected = {(b,p) for b in BACKENDS for p in workers}|{('serial',1)}
        best = set()
        for row in data['rows']:
            expected.remove((row['backend'],int(row['p'])))
            r = {k:float(v) for k,v in row.items() if k!='backend'}
            if (not all(np.isfinite(list(r.values()))) or r['seconds']<=0
                    or r['fe'] != j['n']*(j['it']+1)):
                raise ValueError(path)
            best.add(r['best'])
            rows.append(dict(**j,**r,backend=row['backend'],host=data['host'],block=i))
        if j['suite']=='graphs':
            h=data['history']
            if len(h)!=j['it']+1 or h[-1]!=next(iter(best)) or np.any(np.diff(h)>0):
                raise ValueError('Invalid convergence history')
            for k,value in enumerate(h):
                histories.append(dict(d=j['d'],graph=j['graph'],seed=j['seed'],session=j['session'],
                                      fe=(k+1)*j['n'],gap=value))
        if expected or data['job']!=j or len(best)!=1:
            raise ValueError(path)
    pd.DataFrame(histories).to_csv(folder/'convergence.csv',index=False)
    if activities:
        a=pd.DataFrame(activities)
        for k in ['busy','idle','worker','items','p']:
            a[k]=pd.to_numeric(a[k])
        a.to_csv(folder/'workers.csv',index=False)
        z=a.groupby(['block','d','k','backend','p']).busy.agg(['mean','max','size']).reset_index()
        if not z['size'].eq(z.p).all(): raise ValueError('Missing worker')
        z['balance']=z['mean']/z['max']
        z['imbalance']=1-z.balance
        z.to_csv(folder/'balance.csv',index=False)
    df = pd.DataFrame(rows)
    df['p'] = df.p.astype(int)
    df['other'] = df.seconds-df[PHASES[:-1]].sum(axis=1)
    if (df.other < -1e-8).any():
        raise ValueError('Overlapping phases')
    df['util'] = np.where(df.suite=='profile',df.work/(df.p*(df['eval']+df.fused)),np.nan)
    df.loc[df.suite!='profile','work'] = np.nan
    df.to_csv(folder/'runs.csv',index=False)
    t = df[df.backend!='serial'].copy()
    t['serial'] = t.block.map(df[df.backend=='serial'].set_index('block').seconds)
    t['acceleration'] = t.serial/t.seconds
    t['series_n'] = np.where(t.suite.str.startswith('weak'),t.n/t.p,t.n)
    keys = [x for x in KEY if x!='n']+['series_n','backend']
    base = t[t.p==1][keys+['seconds']].rename(columns={'seconds':'one'})
    t = t.merge(base,on=keys,validate='many_to_one')
    t['speedup'] = t.one/t.seconds
    t['efficiency'] = t.speedup/np.where(t.suite.str.startswith('weak'),1,t.p)
    t.loc[t.suite.str.startswith('weak'),'speedup']=np.nan
    strong=~t.suite.str.startswith('weak')
    t['serial_efficiency']=t.acceleration/t.p
    t['overhead']=(t.p*t.seconds-t.one).where(strong)
    t['karp_flatt']=((1/t.speedup-1/t.p)/(1-1/t.p)).where(strong & (t.p>1))
    t['tau_eval']=t.block.map(df[df.backend=='serial'].set_index('block')['eval'])/t.fe
    t['core_seconds']=t.seconds*t.p
    t['throughput'] = t.fe/t.seconds
    t.to_csv(folder/'paired.csv',index=False)
    return t


def summarize(t,folder):
    rng = np.random.default_rng(202612)
    cols = ['suite','d','n','k','it','graph','backend','p']
    rows = []
    for key,g in t.groupby(cols):
        row = dict(zip(cols,key))
        for metric in ['seconds','acceleration','speedup','efficiency','throughput','util','serial_efficiency','overhead','karp_flatt','tau_eval','core_seconds','best']:
            v = g[metric].dropna()
            if v.empty:
                continue
            if metric in ('overhead','karp_flatt','best'):
                values=v.groupby(g.seed).mean().to_numpy()
                row[metric]=values.mean()
                row[metric+'_low'],row[metric+'_high']=np.percentile(rng.choice(values,(5000,len(values))).mean(axis=1),[2.5,97.5])
                continue
            if (v<=0).any():
                raise ValueError(metric)
            log = np.log(v).groupby(g.seed).mean().to_numpy()
            ci = np.percentile(rng.choice(log,(5000,len(log))).mean(axis=1),[2.5,97.5])
            row[metric] = np.exp(log.mean())
            row[metric+'_low'],row[metric+'_high'] = np.exp(ci)
        row['seeds']=g.seed.nunique()
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(folder/'summary.csv',index=False)
    cost=summary.query("suite=='cost'").sort_values('k')
    series=[]
    for key,g in cost.groupby(['d','backend','p']):
        ok=g[g.efficiency>=.8]
        series.append(dict(zip(['d','backend','p'],key))|dict(
            reached=len(ok)>0,tau80=ok.tau_eval.min() if len(ok) else None))
    pd.DataFrame(series).to_csv(folder/'tau80.csv',index=False)
    return summary


def operating_points(summary, folder, tolerance):
    """Descriptive strong-scaling points. Do not select any Study III method here."""
    rows = []
    strong = summary.loc[summary.suite == 'strong']
    for _, g in strong.groupby(['d','n','k','graph','backend']):
        g = g.sort_values('p')
        fastest = g.loc[g.seconds.idxmin()]
        near = g[g.seconds <= fastest.seconds*(1+tolerance)].iloc[0]
        for rule, row in [('fastest',fastest), ('fewest_within_tolerance',near),
                          ('max_workers',g.iloc[-1])]:
            rows.append(dict(rule=rule,tolerance=tolerance,
                             slowdown_pct=100*(row.seconds/fastest.seconds-1),
                             **row.to_dict()))
    pd.DataFrame(rows).to_csv(folder/'operating_points.csv',index=False)


def plots(t, summary, folder, m):
    """Study I typography, palette and pointwise confidence bands."""
    plt.rcParams.update({
        'font.family':'DejaVu Sans', 'font.size':9, 'font.weight':'normal',
        'axes.labelsize':9, 'axes.titlesize':10, 'axes.titleweight':'normal',
        'axes.labelweight':'normal', 'axes.titlepad':7, 'axes.linewidth':.7,
        'xtick.labelsize':8, 'ytick.labelsize':8, 'legend.fontsize':8,
        'axes.spines.top':False, 'axes.spines.right':False,
        'lines.linewidth':1.6, 'lines.markersize':4, 'pdf.fonttype':42,
        'ps.fonttype':42, 'axes.grid':True, 'grid.alpha':.18,
        'grid.linewidth':.5, 'axes.axisbelow':True, 'figure.titleweight':'normal'
    })
    root = folder/'plots'
    names = ['Global','Ring','Von Neumann','Wheel','Random (k = 4)',
             'Small-world (k = 4)','Scale-free','Random (k = 8)']

    def save(fig, section, name, legend=None, columns=4):
        path = dest/section/(name+'.pdf')
        path.parent.mkdir(parents=True, exist_ok=True)
        if legend is not None:
            handles, labels = legend.get_legend_handles_labels()
            fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,-.025),
                       ncol=columns,frameon=False,borderaxespad=0)
        fig.savefig(path, bbox_inches='tight',pad_inches=.08,
                    metadata={'Title':f'{name} | D = {d} | {m.get("profile","")}'})
        plt.close(fig)
        print(path)

    def worker_axis(ax, values):
        # Actual grid, with its final observation at the right boundary.
        values = sorted(set(map(int,values)))
        if len(values) <= 1:
            ax.set_xticks(values)
            return
        if not m['dense'] and all(v & (v-1) == 0 for v in values):
            ax.set_xscale('log',base=2)
        if len(values) <= 7:
            ticks = values
        else:
            ticks = sorted({values[0],values[-1],*(v for v in values if v % 8 == 0)})
        ax.set_xticks(ticks, [str(p) for p in ticks])
        ax.set_xlim(values[0], values[-1])
        ax.set_xlabel('Workers')

    def curve(ax, data, metric, label, index):
        g = data.sort_values('p')
        x = g.p.to_numpy()
        if not len(x):
            raise ValueError(f'Missing series: {label}, {metric}')
        color = COLORS[index]
        ax.fill_between(x,g[metric+'_low'].to_numpy(),g[metric+'_high'].to_numpy(),
                        color=color,alpha=.12,linewidth=0)
        ax.plot(x,g[metric],marker='os^D'[index],color=color,label=label,
                clip_on=False,markersize=3.6,zorder=3)
        worker_axis(ax,x)
        if metric=='efficiency':
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))

    def ideal(ax, speed=False):
        if speed:
            x = np.linspace(min(ps),max(ps),256)
            ax.plot(x,x,':',lw=1,color='#555',label='_ideal')
        else:
            ax.axhline(1,ls=':',lw=1,color='#555')

    for d,frame in summary.groupby('d'):
        dest = root/f'D{d}'
        ps = sorted(frame.p.unique())
        for metric in ('speedup','efficiency'):
            fig,axes = plt.subplots(1,3,figsize=(8.6,3),layout='constrained',sharey=True)
            for ax,b,label in zip(axes,BACKENDS,LABELS):
                ideal(ax,metric=='speedup')
                for i,(n,g) in enumerate(frame.query("suite=='strong' and backend==@b").groupby('n')):
                    curve(ax,g,metric,f'$N = {n}$',i)
                ax.set_title(label)
            axes[0].set_ylim(bottom=0)
            axes[0].set_ylabel(r'Strong speedup $T_1/T_p$' if metric=='speedup' else 'Strong efficiency')
            save(fig,'01_strong_scaling',f'fig_strong_{metric}_D{d}',axes[0])

        # Additional overview, alongside all original backend comparisons.
        fig,axes = plt.subplots(1,2,figsize=(7.6,3.55),layout='constrained')
        for ax,metric,title in zip(axes,['speedup','efficiency'],['Speedup','Efficiency']):
            ideal(ax,metric=='speedup')
            for i,(n,g) in enumerate(frame.query("suite=='strong' and backend=='fused'").groupby('n')):
                curve(ax,g,metric,f'$N = {n}$',i)
            ax.set_title(title)
            ax.set_ylim(bottom=0)
        axes[0].set_ylabel(r'$T_1/T_p$')
        axes[1].set_ylabel(r'$T_1/(pT_p)$')
        fig.suptitle(f'Fused  ·  Strong scaling  ·  D = {d}',fontsize=10,fontweight='normal')
        save(fig,'01_strong_scaling',f'fig_fused_D{d}',axes[0])

        for suite in sorted(x for x in frame.suite.unique() if x.startswith('weak')):
            fig,axes = plt.subplots(1,2,figsize=(7.4,3.2),layout='constrained')
            for i,b in enumerate(BACKENDS):
                for ax,metric in zip(axes,['seconds','efficiency']):
                    curve(ax,frame.query("suite==@suite and backend==@b"),metric,LABELS[i],i)
            ideal(axes[1])
            axes[0].set(title='Execution time',ylabel='Wall time (s)')
            axes[1].set(title=f'Weak scaling, N/p = {suite[4:]}',ylabel='Weak efficiency')
            for ax in axes:
                ax.set_ylim(bottom=0)
            save(fig,'02_weak_scaling',f'fig_{suite}_scaling_D{d}',axes[0])
    
        cost = frame[frame.suite=='cost']
        step = max(1,int(np.ceil(len(ps)/12)))
        fig,axes = plt.subplots(3,1,figsize=(7.4, max(5,2.1+len(cost.k.unique())*.95)),
                                layout='constrained')
        for ax,b,label in zip(axes,BACKENDS,LABELS):
            grid = cost[cost.backend==b].pivot(index='k',columns='p',values='efficiency')
            ax.grid(False)
            im = ax.imshow(grid,aspect='auto',origin='lower',cmap='viridis',
                           vmin=0,vmax=max(1,cost.efficiency.max()))
            tick_idx = sorted({*range(0,len(ps),step),len(ps)-1})
            ax.set_xticks(tick_idx,grid.columns[tick_idx])
            ax.set_yticks(range(len(grid)),grid.index)
            ax.set(title=label,ylabel='RK4 steps')
            if len(ps)<=10:
                for (y,x),v in np.ndenumerate(grid.to_numpy()):
                    ax.text(x,y,f'{v:.1%}',ha='center',va='center',fontsize=8,
                            color='white' if im.norm(v)<.5 else '#111')
        axes[-1].set_xlabel('Workers')
        fig.colorbar(im,ax=axes,label='Strong efficiency',format=PercentFormatter(1,decimals=0))
        save(fig,'03_granularity',f'fig_efficiency_by_cost_D{d}')

        for k,r in t.query("suite=='profile' and d==@d").groupby('k'):
            fig,axes = plt.subplots(1,3,figsize=(8.6,3),layout='constrained',sharey=True)
            for ax,b,label in zip(axes,BACKENDS,LABELS):
                w = r[r.backend==b]
                shares = w[PHASES].div(w.seconds,axis=0).groupby(w.p).mean()
                shares.columns=['Setup','Social selection','Propagation','Evaluation',
                                'Propagation + evaluation','Other']
                shares.plot.bar(stacked=True,ax=ax,rot=0,legend=False,width=.72,
                                color=['#adbcc7',COLORS[3],'#c68c24',COLORS[0],COLORS[2],'#677885'])
                ax.grid(False,axis='x')
                ax.set(title=label,xlabel='Workers',ylim=(0,1.01))
                ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
                if len(shares)>10:
                    ix = sorted({*range(0,len(shares),step),len(shares)-1})
                    ax.set_xticks(ix,shares.index[ix])
            axes[0].set_ylabel('Mean share of wall time')
            save(fig,'04_profiling',f'fig_phases_D{d}_K{k}',axes[0],3)

        graphs = frame[frame.suite=='graphs']
        ymax = 1.05*max(1,graphs.efficiency_high.max())
        for group in range(2):
            fig,axes = plt.subplots(2,2,figsize=(7.4,5.1),layout='constrained',sharey=True)
            for offset,ax in enumerate(axes.flat):
                i = 4*group+offset
                ideal(ax)
                for c,b in enumerate(BACKENDS):
                    curve(ax,graphs.query('graph==@i and backend==@b'),'efficiency',LABELS[c],c)
                ax.set(title=names[i],ylim=(0,ymax))
                if offset%2==0:
                    ax.set_ylabel('Strong efficiency')
            save(fig,'05_topologies',f'fig_topologies_D{d}_{group+1:02d}',axes[0,0])

        history=pd.read_csv(folder/'convergence.csv')
        fig,ax=plt.subplots(figsize=(6,3.8))
        for i,g in history[history.d==d].groupby('graph'):
            g.groupby('fe').gap.median().clip(lower=1e-16).plot(ax=ax,label=names[int(i)])
        ax.set(yscale='log',xlabel='Function evaluations',ylabel='Median gap')
        save(fig,'05_topologies',f'fig_convergence_D{d}',ax,3)
        balance=pd.read_csv(folder/'balance.csv')
        for k,r in balance[balance.d==d].groupby('k'):
            fig,ax=plt.subplots(figsize=(5,3))
            for i,b in enumerate(BACKENDS):
                g=r[r.backend==b].groupby('p').balance.mean()
                ax.plot(g.index,g.values,'o-',label=LABELS[i],color=COLORS[i],clip_on=False)
                worker_axis(ax,g.index)
            ax.set(ylim=(0,1.05),xlabel='Workers',ylabel='Mean / maximum busy time')
            save(fig,'06_balance',f'fig_balance_D{d}_K{k}',ax)
        for metric,label in [('overhead','Overhead (s)'),('karp_flatt','Karp–Flatt fraction'),
                             ('acceleration','Serial time / parallel time')]:
            if metric not in frame or frame[metric].isna().all(): continue
            fig,axes=plt.subplots(1,3,figsize=(8.6,3),layout='constrained',sharey=True)
            for ax,b,title in zip(axes,BACKENDS,LABELS):
                for i,(n,r) in enumerate(frame.query("suite=='strong' and backend==@b").groupby('n')):
                    curve(ax,r.dropna(subset=[metric]),metric,f'N = {n}',i)
                ax.set_title(title)
            axes[0].set_ylabel(label)
            save(fig,'07_scalability',f'fig_{metric}_D{d}',axes[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--plots-only',action='store_true',help='Read paired.csv and summary.csv without changing them')
    args = parser.parse_args()
    folder = args.folder
    if args.plots_only:
        data = pd.read_csv(folder/'paired.csv')
        summary = pd.read_csv(folder/'summary.csv')
        workers = sorted(summary.p.unique())
        manifest = json.loads((folder/'manifest.json').read_text()) if (folder/'manifest.json').exists() else dict(dense=workers==list(range(1,max(workers)+1)))
    else:
        manifest = json.loads((folder/'manifest.json').read_text())
        data = collect(folder,manifest)
        summary = summarize(data,folder)
    operating_points(summary,folder,manifest.get('config',{}).get('tolerance',0.05))
    plots(data,summary,folder,manifest)
