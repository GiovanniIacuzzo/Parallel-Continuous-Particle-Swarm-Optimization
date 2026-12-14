"""Vector PDF figures, English labels, fixed palette and print-sized fonts."""
from __future__ import annotations
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from python.core.common import read,LABELS

COLORS=['#1f5b85','#c4452d','#26847d','#8c64a4','#c68c24','#677885','#8a5538','#658b3c','#b45b91','#3d6e70','#777777']
ARCH_COLORS=dict(serial='#252525',master_slave='#1f5b85',particle_parallel='#c4452d',asynchronous='#26847d',islands='#8c64a4')
BASE_COLORS=[c for i,c in enumerate(COLORS) if i!=1]
NAMES={'CPSO selected framework':'CPSO selected','classic_gbest':'Classic gbest','inertia_gbest':'Inertia gbest','inertia_lbest_ring':'Inertia ring',
       'constriction_gbest':'Constriction','clpso':'CLPSO','slpso':'SL-PSO','spso2011':'SPSO-2011',
       'fips_ring':'FIPS','cso':'CSO','dms_pso':'DMS-PSO','CPSO serial reference':'CPSO reference (serial)'}


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,
        'axes.spines.right':False,'lines.linewidth':1.6,'lines.markersize':4,
        'pdf.fonttype':42,'ps.fonttype':42,'axes.grid':True,'grid.alpha':.18,'grid.linewidth':.5})


def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)


def legend(fig,ax,ncol=3):
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,-.08),borderaxespad=0,ncol=ncol,frameon=False)


def dt_figures(base,design,phase):
    style();out=base/'01_dt'/phase/'analysis';a=pd.read_csv(out/'paired_results.csv')
    dest=base/'figures'/'01_dt'/phase
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.2),layout='constrained')
    for j,(it,g) in enumerate(a.groupby('iterations')):
        means=g.groupby(['seed','dt']).score.mean().unstack();rng=np.random.default_rng(912)
        boot=means.to_numpy()[rng.integers(len(means),size=(design['inference']['bootstrap'],len(means)))].mean(axis=1)
        x=means.columns.to_numpy(float);y=means.mean().to_numpy()
        axes[0].plot(x,y,'o-',color=COLORS[j],label=f'{design["population"]*(it+1):,} FE')
        axes[0].fill_between(x,np.quantile(boot,.025,axis=0),np.quantile(boot,.975,axis=0),color=COLORS[j],alpha=.12)
        au=g.groupby('dt').anytime_log_residual.mean()
        axes[1].plot(au.index,au.values,'o-',color=COLORS[j])
    frozen=read(base/'01_dt/selection/frozen.json')['dt']
    for ax in axes:
        ax.set_xscale('log');ax.set_xlabel(r'Time step $dt$');ax.axvline(frozen,color='#555',ls=':',lw=1.)
    axes[0].set(title='Final residual',ylabel=r'Mean $\log_{10}(f_B/f_0)$')
    axes[1].set(title='Anytime improvement',ylabel='Mean integrated log residual')
    legend(fig,axes[0]);fig.subplots_adjust(bottom=.22) if not fig.get_constrained_layout() else None
    save(fig,dest/'fig_dt_budget_sensitivity.pdf')
    for d,group in a.groupby('dimension'):
        funcs=list(group.benchmark.unique());cols=min(3,len(funcs));nrows=math.ceil(len(funcs)/cols)
        fig,axes=plt.subplots(nrows,cols,figsize=(7.4,2.5*nrows),squeeze=False,layout='constrained')
        for ax,(b,g) in zip(axes.flat,group.groupby('benchmark')):
            for j,(it,gg) in enumerate(g.groupby('iterations')):
                stats=gg.groupby('dt').score.agg(['mean','std','count'])
                ax.plot(stats.index,stats['mean'],'o-',color=COLORS[j],label=f'{design["population"]*(it+1):,} FE')
            ax.set_xscale('log');ax.set(title=b.capitalize(),xlabel=r'$dt$',ylabel='Mean log residual')
            ax.axvline(frozen,color='#555',ls=':',lw=1.)
        for ax in list(axes.flat)[len(funcs):]:ax.set_visible(False)
        legend(fig,axes.flat[0]);save(fig,dest/f'fig_dt_profiles_d{d}.pdf')
    if phase=='holdout':
        a=pd.read_csv(out/'contrasts.csv');a=a[a.scope.isin(['all_budgets_cells','budget'])]
        fig,ax=plt.subplots(figsize=(7.4,max(3.,.32*len(a)+.8)),layout='constrained')
        y=np.arange(len(a));labels=[f"{r.candidate:g} vs {r.opponent:g} | "+('all budgets' if r.iterations==0 else f'K={r.iterations}') for r in a.itertuples()]
        for i,r in enumerate(a.itertuples()):
            ax.plot([r.lo,r.hi],[i,i],color=COLORS[0]);ax.plot(r.effect,i,'o',color=COLORS[0])
        ax.set_yticks(y,labels);ax.axvline(0,color='#555',ls=':');ax.invert_yaxis()
        ax.set_xlabel('Paired mean log-residual difference (negative favors frozen dt)')
        save(fig,dest/'fig_dt_holdout_effects.pdf')


