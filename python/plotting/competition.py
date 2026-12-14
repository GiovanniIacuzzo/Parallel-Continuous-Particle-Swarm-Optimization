import numpy as np
import matplotlib.pyplot as plt
from .dt import style,save


def draw(folder,df,targets,detail,ert):
    style()
    for axis,group in df.groupby('axis'):
        budget=group.budget.max()
        dest=folder/'figures'/axis
        hit=targets[(targets.axis==axis)&(targets.budget==budget)]
        matrix=ert.xs((axis,budget),level=('axis','budget'))
        ratio=matrix.div(matrix.min(axis=1),axis=0)
        for profile in (True,False):
            fig,ax=plt.subplots(figsize=(7,3.8))
            for i,m in enumerate(matrix.columns):
                sub=hit[hit.method==m]
                values=ratio[m] if profile else sub.cost.where(sub.success==1)
                x=np.sort(values[np.isfinite(values)])
                right=100 if profile else budget
                x=x[x<=right]
                # Include censored runs in the denominator even if all trials fail.
                lo=1. if profile else min(1.,right/1000,x[0] if len(x) else right)
                ax.step(np.r_[lo,x,right],np.r_[0,np.arange(1,len(x)+1),len(x)]/len(values),
                        where='post',label=m.replace('_',' '),lw=2 if m=='cpso_selected' else 1,
                        ls=['-',':','--','-.'][i%4])
            ax.set(xscale='log',ylim=(0,1.03),ylabel='Fraction of targets',
                   xlabel='ERT / best ERT' if profile else 'Time (s)' if axis=='time' else 'Function evaluations')
            ax.set_xlim(right=right)
            ax.legend(loc='center left',bbox_to_anchor=(1,0.5),frameon=False)
            save(fig,dest/('performance.pdf' if profile else 'ecdf.pdf'))
        table=detail[(detail.axis==axis)&(detail.budget==budget)].pivot(index='opponent',columns='function',values='outcome')
        fig,ax=plt.subplots(figsize=(max(5,len(table.columns)*.35),3.7))
        ax.imshow(table.apply(lambda s:s.map({'W':1,'L':-1,'T':0})).to_numpy(float),
                  cmap='RdBu',vmin=-1.5,vmax=1.5,aspect='auto')
        ax.set_xticks(range(len(table.columns)),table.columns,rotation=60)
        ax.set_yticks(range(len(table)),table.index)
        for (i,j),v in np.ndenumerate(table.to_numpy()):
            ax.text(j,i,v,ha='center',va='center',fontsize=8)
        ax.grid(False)
        save(fig,dest/'challenges.pdf')
