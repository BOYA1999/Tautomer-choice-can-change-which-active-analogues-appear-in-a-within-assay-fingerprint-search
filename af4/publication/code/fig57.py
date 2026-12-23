"""Recreate the paired ChEMBL and equal-workload graphics from Additional file 2.

Run python code/fig57.py, or append 5 or 7 for one figure. No model fitting.
The two bootstrap tables come from the corresponding original analyses.
"""
import sys
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from style8 import (AF2, figmm, label, save, BLUE, RED, GREEN, GRAY, BLACK)

EV = AF2/'external/evidence'
R = AF2/'results'
COHORTS = ['initial', 'additional', 'patent']
SERIES = ['Initial', 'Additional', 'Patents']
CLK = 'CHEMBL5363955'
PDGF = 'CHEMBL832268'
GUIDE = '#D9DDE0'
MID = '#50565C'

def read(cohort):
    return pd.read_csv(EV/f'{cohort}_rankings.csv.gz').query('unique_first == 1').copy()

def smalltext(fig, x, y, text, size=7.5, ha='left', color=BLACK, **kw):
    return fig.text(x, y, text, va='center', ha=ha, size=size, color=color, **kw)

def marker(fig, x, y, m, col, size=4.3, hollow=False):
    fig.add_artist(Line2D([x], [y], transform=fig.transFigure, linestyle='none',
                         marker=m, markersize=size, markerfacecolor='white' if hollow else col,
                         markeredgewidth=.68, markeredgecolor=col))

def guide(fig, x1, x2, y, col=GUIDE, w=.5):
    fig.add_artist(Line2D([x1, x2], [y,y], transform=fig.transFigure, lw=w, c=col))

def signed(v, digits=2, always=True):
    t = f'{abs(v):.{digits}f}'
    if float(t)==0:
        return t
    return ('−' if v<0 else '+' if always else '')+t

def figure5():
    # Aggregate panel size directly from eligible active queries, not all assay records.
    data = [read(s) for s in COHORTS[:2]]
    panels = [t.groupby('assay')['active_change'].agg(['sum', 'size', 'mean']) for t in data]
    ints = pd.read_csv(R/'paired_intervals.csv').query("clustering=='assay'").set_index(['cohort','metric'])
    co = ['initial', 'repeat']
    cols, shapes = [BLUE,RED], ['o','s']
    for j,(t,p) in enumerate(zip(data, panels)):
        for k,raw in [('top10_active_changed','active_change'),('count_changed','active_number'),('better_changed','switch')]:
            r=ints.loc[co[j],k]
            assert (r.n,r.total)==(len(t),int(t[raw].sum()))
        c=t[t.common==1]
        for k,raw in [('unfiltered','fixed'),('cutoff','filter'),('equal','equal')]:
            r=ints.loc[co[j],k]
            assert (r.n,r.total)==(len(c),int(c[f'C_{raw}_matched'].sum()-c[f'C_{raw}_other'].sum()))
    f=figmm(148)
    # A. The rate is conditional on the observed query count in each assay.
    label(f,'a',.005,.989)
    ax=f.add_axes([.082,.506,.540,.448])
    ax.set_xscale('log')
    ax.set(xlim=(8,804),ylim=(-2,104),yticks=range(0,101,20))
    ax.set_xticks([10,20,50,100,200,500],['10','20','50','100','200','500'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel('Eligible queries per assay (log scale)',labelpad=3)
    ax.set_ylabel('Queries with a changed active set (%)',labelpad=3)
    ax.set_axisbelow(True)
    ax.grid(axis='y', lw=.4, color=GUIDE)
    for j,t in enumerate(panels):
        affected=t[t['sum']>0]
        ax.scatter(affected['size'], 100*affected['mean'], s=23 if not j else 18, lw=.53,
                   edgecolor='white',facecolor=cols[j],marker=shapes[j],alpha=.80,zorder=4-j)
    # The numerator and denominator accompany the two named assays.
    for aid,name,loc,align in [(PDGF,'PDGFRβ',(27,99),'right'),(CLK,'CLK2',(155,91.5),'left')]:
        p=panels[0].loc[aid]
        point=(p['size'],p['mean']*100)
        ax.scatter(*point,s=41,facecolor=BLUE,edgecolor='white',lw=.5,zorder=5)
        ax.annotate(f"{name}   {int(p['sum'])}/{int(p['size'])}", xy=point, xytext=loc,ha=align,
                    va='center',size=8.15,weight='bold',
                    arrowprops={'arrowstyle':'-', 'lw':.6,'color':MID,'shrinkA':1,'shrinkB':4},zorder=6)
    # Counts of assays with an unchanged active set sit in unoccupied space.
    ax.text(.955,.438,'Assays without a change',transform=ax.transAxes,size=7.6,ha='right',color=MID)
    for j,t in enumerate(panels):
        y=.351-j*.069
        ax.plot(.633,y,transform=ax.transAxes,marker=shapes[j],color=cols[j],ms=4.4,ls='none')
        ax.text(.66,y,SERIES[j],transform=ax.transAxes,va='center',size=7.7)
        ax.text(.955,y,f"{(t['sum']==0).sum()}/{len(t)}",transform=ax.transAxes,ha='right',va='center',size=7.7)
    # B. One highlighted cell per ranking; no interpolation between drawings.
    label(f,'b',.647,.989)
    cases=pd.read_csv(R/'case_ranking.csv')
    ax=f.add_axes([.668,.456,.33,.51])
    ax.set(xlim=(0,14),ylim=(-.9,7.32))
    ax.axis('off')
    ax.text(.05,7.04,'PDGFRβ',ha='left',va='center',size=8.3,weight='bold')
    ax.text(6.90,7.04,'Neighbour rank',ha='center',va='center',size=8)
    ax.text(12.46,7.04,'Tanimoto',ha='center',va='center',size=7.5)
    rank_x=lambda n:3.59+.946*(n-7)
    for k in range(7,15):
        ax.text(rank_x(k),6.44,str(k),ha='center',va='center',size=7.3,color=BLACK if k<=10 else MID)
    for j,(query,cid) in enumerate([('CHEMBL184913','CHEMBL186618'),('CHEMBL363922','CHEMBL182515')]):
        rows=cases[(cases['query']==query)&(cases.candidate==cid)].set_index('form')
        yy=5.55-j*3.32
        ax.text(.05,yy,f"{cid}   {rows.loc['P','nM']:.0f} nM",va='center',ha='left',size=7.8,weight='bold')
        for k,form in enumerate(['P','C']):
            y=yy-.91-.88*k
            rank=rows.loc[form,'rank']
            ax.text(.05,y,['Parent','Canonical'][k],va='center',ha='left',size=7.5)
            for r in range(7,15):
                ax.plot(rank_x(r),y,ls='none',marker='s',ms=9.8,markeredgewidth=0,
                        color=(GREEN if r<=10 else MID) if r==rank else ('#D7EDE8' if r<=10 else '#F0F1F2'))
            ax.text(rank_x(rank),y,f'{rank:.0f}',va='center',ha='center',size=7.2,weight='bold',color='white')
            ax.text(12.46,y,f"{rows.loc[form,'score']:.3f}",ha='center',va='center',size=7.7)
        ax.plot([rank_x(10.5)]*2,[yy-.48,yy-2.22],color=MID,lw=.65)
    # C–D. Pointwise panel bootstrap intervals for two sets of eligibility rules.
    label(f,'c',.005,.400)
    label(f,'d',.493,.400)
    for h,(xs,metrics,names,ylab) in enumerate([
        (.085,['top10_active_changed','count_changed','better_changed'],
         ['Active\nidentities','Active\ncount','Tenfold\nretrieval'],'Queries affected (%)'),
        (.571,['unfiltered','cutoff','equal'],
         ['Ten, no\ncutoff','Up to ten\nat ≥0.50','Equal lengths\nat ≥0.50'],'Canonical − parent (pp)')]):
        ax=f.add_axes([xs,.081,.383 if not h else .415,.261])
        ax.set(xlim=(-.52,2.52),ylim=(-2.7,4.18) if h else (0,18.7),
               yticks=np.arange(-2,5,1) if h else np.arange(0,19,3))
        ax.set_ylabel(ylab,labelpad=3.5)
        ax.set_xticks([0,1,2],names)
        ax.tick_params(axis='x',length=0,pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.44,color=GUIDE)
        if h: ax.axhline(0,lw=.7,c=MID)
        for j,s in enumerate(co):
            n=ints.loc[s,metrics[0]].n
            markx=xs+.017+j*.181
            marker(f,markx,.378,shapes[j],cols[j],4.2)
            smalltext(f,markx+.016,.378,f'{SERIES[j]} ({int(n):,})',size=7.5)
            for k,metric in enumerate(metrics):
                v=ints.loc[s,metric]
                mean,lo,hi=100*np.array((v['mean'],v.lo,v.hi))
                x=k+(-.143 if j==0 else .143)
                ax.errorbar(x,mean, yerr=[[mean-lo],[hi-mean]],fmt=shapes[j],color=cols[j],
                            markeredgecolor='white',markeredgewidth=.5,ms=5.4,capsize=2.4,lw=1,zorder=4)
                ax.annotate(signed(mean,always=bool(h)),xy=(x,mean),xytext=(-4.2 if not j else 4.2, ([0,0,3] if not j else [-3,1,-4])[k] if h else 0),
                            va='center',ha='right' if not j else 'left',xycoords='data',textcoords='offset points',
                            size=7.2,color=cols[j],bbox=dict(facecolor="white",edgecolor="none",pad=.15))
    save(f,5)


def figure7():
    # Restrict denominators only for displaying the conditional workload distribution.
    # The effect estimates below use all eligible queries, even for identical lists.
    t = [read(s) for s in COHORTS]
    contrasts = pd.read_csv(EV/'paired_results.csv').set_index(['series','subset','metric'])
    for j,raw in enumerate(t):
        assert (raw.extra > 0).equals((raw.any_change == 1))
        lengths=np.array([len(set(p.split('|')[:10]) | set(c.split('|')[:10]))
                         for p,c in zip(raw.P_ids,raw.C_ids)])
        assert np.array_equal(lengths,raw.extra+10)
        for metric,ext in [('U_extendC','extend_C'),('U_extendP','extend_P')]:
            for sub in (['all','omit_CLK2'] if j==0 else ['all']):
                r=contrasts.loc[COHORTS[j],sub,metric]
                q=raw if sub=='all' else raw.loc[raw.assay.ne(CLK)]
                dif=q.U-q[ext]
                assert (len(q),q.extra.sum(),sum(dif>0),sum(dif<0))==(r.n,r.extra_records,r.left_only,r.right_only)
                assert abs(100*dif.mean()-r.estimate)<1e-9
                assert (q.U >= q.better_C).all() and (q.U >= q.better_P).all()
    f=figmm(148)
    label(f,'a',.005,.989)
    label(f,'b',.005,.707)
    label(f,'c',.005,.252)
    # A and B share the same x axis in each series. A conditional histogram of
    # workload, then the individual discordances at the corresponding workload.
    for j,raw in enumerate(t):
        # Allocate a wider column to the initial cohort without changing y scales.
        pos,width=[(.08,.366),(.477,.220),(.726,.261)][j]
        sub=raw.loc[raw.extra>0]
        vals=sub.groupby('extra').size().reindex(range(1,11),fill_value=0)
        mid=pos+width/2
        smalltext(f,mid,.974,['Initial ChEMBL','Additional ChEMBL','BindingDB patents'][j],
                  ha='center',size=8.4,weight='bold')
        smalltext(f,mid,.941,f'{len(sub):,} queries, {sub.extra.sum():,} extra positions',ha='center',size=7.2)
        ax=f.add_axes([pos,.759,width,.154])
        heights=100*vals/len(sub)
        ax.bar(vals.index,heights,width=.84,edgecolor='none',color='#889AA6')
        ax.set(ylim=(0,41),xlim=(.45,10.55),yticks=[0,10,20,30,40])
        ax.set_xticks(range(1,11))
        ax.set_axisbelow(True)
        ax.grid(lw=.42,color=GUIDE,axis='y')
        ax.tick_params(axis='x',length=0)
        if j==0:
            ax.set_ylabel('Affected queries (%)',labelpad=4)
        else:
            ax.tick_params(axis='y',left=False,labelleft=False)
            ax.spines['left'].set_visible(False)
        for x,v in enumerate(vals,start=1):
            ax.text(x,100*v/len(sub)+.81,str(v),ha='center',va='bottom',size=6.9,color=MID,bbox=dict(facecolor='white',edgecolor='none',pad=.06))
        q=sub[sub.U!=sub.extend_C].copy()
        q['union_only']=q.U>q.extend_C
        q['clk']=q.assay==CLK
        q.sort_values(['clk','assay','query'],ascending=[False,True,True],inplace=True)
        q['level']=q.groupby(['extra','union_only']).cumcount()+1
        q['level']=np.where(q.union_only,q.level-0.5,-q.level+0.5)
        assert q.level.max()<=16 and q.level.min()>=-6
        ax=f.add_axes([pos,.337,width,.314])
        ax.set(xlim=(.45,10.55),ylim=(-6.6,16.6),yticks=[-6,-3,0,4,8,12,16])
        ax.set_xticks(range(1,11))
        ax.tick_params(axis='x',length=0)
        ax.axhline(0,c=MID,lw=.65)
        ax.spines['bottom'].set_visible(False)
        if j==0:
            ax.set_yticklabels(['6','3','0','4','8','12','16'])
            ax.set_ylabel('Discordant queries',labelpad=4)
        else:
            ax.tick_params(axis='y',left=False,labelleft=False)
            ax.spines['left'].set_visible(False)
        for mask,c,m in [(q.clk,GREEN,'s'),(q.union_only&~q.clk,BLUE,'o'),(~q.union_only,RED,'o')]:
            p=q.loc[mask]
            ax.scatter(p.extra,p.level,s=16,marker=m,facecolor=c,lw=0,zorder=4)
        r=contrasts.loc[COHORTS[j],'all','U_extendC']
        ax.text(10.44,14.6,f'{int(r.left_only)} union only',ha='right',va='center',size=7.6)
        ax.text(10.44,12.25,f'{int(r.right_only)} extension only',ha='right',va='center',size=7.6)
        if j==0:
            ax.annotate(f'CLK2   {q.clk.sum()} of {int(r.left_only)}',xy=(3.02,10.25),xytext=(5.35,8.0),ha='left',va='center',
                        arrowprops=dict(arrowstyle='-',lw=.65,color=GREEN,shrinkA=.8,shrinkB=5),
                        color=GREEN,size=8.6,weight='bold')
    for x,c,m,s in [(.115,GREEN,'s','Union only, CLK2 assay'),(.384,BLUE,'o','Union only, other assays'),
                     (.689,RED,'o','Canonical extension only')]:
        marker(f,x,.687,m,c,4)
        smalltext(f,x+.015,.687,s,size=7.55)
    smalltext(f,.535,.282,'Additional review positions beyond ten',ha='center',size=8.0)
    # C. Joint display of the two choices of extension, including signed net counts.
    xs=[.053,.375,.465,.588,.752,.879]
    smalltext(f,xs[0],.207,'Series',weight='bold')
    smalltext(f,xs[1],.207,'Queries',ha='right',weight='bold')
    for idx,name in [(2,'Union − canonical extension'),(4,'Union − parent extension')]:
        smalltext(f,(xs[idx]+xs[idx+1])/2,.236,name,ha='center',weight='bold',size=8.05)
        smalltext(f,xs[idx],.207,'Net',ha='right')
        smalltext(f,xs[idx+1],.207,'pp [95% interval]',ha='center')
    guide(f,.051,.989,.186,MID,.54)
    for i,(j,key,name) in enumerate([(0,'all','Initial'),(0,'omit_CLK2','Initial without CLK2'),
                                     (1,'all','Additional'),(2,'all','Patents')]):
        y=.160-i*.044
        smalltext(f,xs[0],y,name,size=7.6)
        for k,met in enumerate(['U_extendC','U_extendP']):
            r=contrasts.loc[COHORTS[j],key,met]
            if k==0:
                smalltext(f,xs[1],y,f'{r.n:,.0f}',ha='right',size=7.6)
            value=signed(r.estimate,3)
            bounds=f'[{signed(r.lo,3,False)}, {signed(r.hi,3,False)}]'
            smalltext(f,xs[2+2*k],y,signed(r.net,0),ha='right',size=7.6,weight='bold' if j==0 and not k else 'normal')
            smalltext(f,xs[3+2*k],y,f'{value}  {bounds}',ha='center',size=7.6)
    save(f,7)

if __name__=='__main__':
    for key in sys.argv[1:] or ['5','7']:
        {'5': figure5, '7': figure7}[key]()

