"""Figures 2 and 3. Run from any folder with python code/fig23.py.

Inputs come from the companion assay archive unpacked as af2.
Proportions use the relevant denominator for each edit. For Fig. 3b,c the
original unique-first condition is fixed before any further processing.
"""
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib.colors as colors
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from style8 import *

SCHEME = ['ecfp4','ecfp6','maccs','atompair','torsion','rdkit']
NAMES = ['ECFP4','ECFP6','MACCS','Atom pair','Torsion','RDKit path']
EDIT = ['tautomer','charge','salt','shuffle']
EDITS = ['Tautomer','Charge','Salt','Atom order']
GRID = '#D0D5D8'
DK = '#575B5E'
with ZipFile(AF2/'inputs/benchmark.zip') as z:
    study = pd.read_csv(z.open('results/study1_audit.csv'))
study['rule'] = study.config.str[0]
by_edit = study[study.rule=='B'].set_index(['scheme','kind'])
taut = study[study.kind=='tautomer'].set_index(['scheme','rule'])
N = [int(by_edit.loc[(SCHEME[0],e),'n']) for e in EDIT]
for s in SCHEME:
    assert [int(by_edit.loc[(s,e),'n']) for e in EDIT]==N
    assert [int(taut.loc[(s,e),'n']) for e in 'ABCDE']==[N[0]]*5
order = np.arange(6)[::-1]

def xpos(fig,tag,x,y,txt,fontsize=8.5):
    label(fig,tag,x,y)
    fig.text(x+.029,y-.007,txt,ha='left',va='top',fontsize=fontsize)

def stick(ax,rows=True,showleft=False):
    for sp in ['left','right','top']:
        ax.spines[sp].set_visible(False)
    if rows:
        ax.set_ylim(-.59,5.59)
        ax.set_yticks(order,NAMES if showleft else [])
        ax.tick_params(axis='y',length=0,pad=4)

def fig2():
    fig=figmm(132)
    xpos(fig,'a',.006,.986,'Tautomer')
    xpos(fig,'b',.532,.986,'Other query edits')
    legend=[Line2D([0],[0],linestyle='None',marker='o',mfc='white',mec=BLUE,ms=4.6,mew=.95,label='First, ties included'),
            Line2D([0],[0],linestyle='None',marker='D',mfc=BLACK,mec=BLACK,mew=.6,ms=3.3,label='Unique first')]
    fig.legend(handles=legend,ncol=2,loc='upper right',bbox_to_anchor=(.994,.988),borderaxespad=.12,
               handletextpad=.35,columnspacing=1.2,handlelength=.8)
    lefts=[.114,.551,.704,.854]
    widths=[.389,.116,.116,.116]
    for j,edit in enumerate(EDIT):
        x,w=lefts[j],widths[j]
        a=fig.add_axes([x,.649,w,.269])
        stick(a,showleft=(j==0))
        ticks=[60,70,80,90,100] if j==0 else [92,96,100]
        a.set_xlim((59,101.1) if j==0 else (91.75,100.36))
        a.set_xticks(ticks)
        a.grid(axis='x',color=GRID,linewidth=.5,alpha=.83)
        a.set_axisbelow(True)
        for s,y in zip(SCHEME,order):
            row=by_edit.loc[(s,edit)]
            inc,uniq=row['recall@1']*100,row['recall@1_excl']*100
            a.plot([uniq,inc],[y-.115,y+.115],color=GRAY,lw=.8,zorder=1)
            a.scatter(inc,y+.115,marker='o',s=(27 if not j else 20),fc='white',ec=BLUE,lw=.85,zorder=2)
            a.scatter(uniq,y-.115,marker='D',s=(15 if not j else 11),fc=BLACK,ec='white',lw=.27,zorder=3)
            if j==0:
                a.annotate(f'{inc:.1f} / {uniq:.1f}',xy=((uniq if inc>80 else inc),y),
                    xytext=((-4 if inc>80 else 4),0),textcoords='offset points',
                    ha=('right' if inc>80 else 'left'),va='center',fontsize=7.7,color=DK)
        a.set_title(f'{EDITS[j]} (n = {N[j]:,})' if j else f'n = {N[j]:,}',fontsize=7.6 if j else 8,pad=3)
    fig.text(.545,.599,'Reference ranked first (%)',ha='center',va='center')
    xpos(fig,'c',.006,.554,'Mean replacements per ten')
    ax=fig.add_axes([.106,.091,.303,.350])
    ax.set_xlim(-.5,3.5)
    ax.set_ylim(-.5,5.5)
    ax.set_yticks(order,NAMES)
    ax.set_xticks(range(4),EDITS)
    ax.xaxis.tick_top()
    ax.tick_params(axis='x',labelsize=7.25,length=0,pad=4)
    ax.tick_params(axis='y',length=0,pad=4)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for j,e in enumerate(EDIT):
        for y,s in zip(order,SCHEME):
            value=by_edit.loc[(s,e),'replaced']
            if value > 0:
                ax.scatter(j,y,s=value*46,marker='o',fc='#D7E4F2',ec='none')
            lab= ('0' if value==0 else f'{value:.2f}' if value>.01 else f'{value:.4f}')
            ax.text(j,y,lab,fontsize=7.4,ha='center',va='center',color=GRAY if value==0 else BLACK)
    common=pd.read_csv(AF2/'sensitivity/common_inputs.csv')
    xpos(fig,'d',.424,.554,f'ECFP4 on the same {len(common):,} structures')
    parent=pd.read_csv(AF2/'sensitivity/parent_prep_summary.csv').set_index('edit')
    assert common.lib_pos.is_unique
    ax=fig.add_axes([.548,.094,.281,.363])
    ax.set_xlim(-.5,10.5)
    ax.set_ylim(0,3.3)
    ax.set_yticks([2.56,1.46,.36],EDITS[:3])
    ax.set_xticks(np.arange(11))
    ax.tick_params(axis='y',length=0,pad=22,labelsize=7.8)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Replacements per ten',labelpad=3.3)
    for j,y in enumerate([2.20,1.10,0]):
        e=EDIT[j]
        p=parent.loc[e]
        assert (p.n==len(common) and p.raw_replacements==common[e].sum()
                and p.prepared_fp_equal==p.prepared_smiles_equal)
        vals=np.bincount(common[e].values,minlength=11)/len(common)
        assert vals.max() < .2
        ax.axhline(y,linewidth=.45,color=GRAY)
        ax.bar(np.arange(11),vals*5,bottom=y,width=.88,linewidth=0,
               color=[RED,BLUE,BLUE][j])
        ax.hlines(y+.5,-.5,10.5,color=BLACK,ls=(0,(2,2)),lw=.5,zorder=1.6)
        ax.text(-.72,y+.5,'10%',color=DK,fontsize=7.0,ha='right',va='center')
        for x,txt in [(.866,f'{common[e].mean():.2f}'),(.947,f'{int(p.prepared_fp_equal):,}')]:
            fig.text(x,.094+(y+.36)/3.3*.363,txt,ha='center',va='center',fontsize=8.5,
                     fontweight='bold' if x>.90 else 'normal',color=(RED if j==0 else BLUE) if x>.90 else BLACK)
    for x,txt in [(.6885,'Before parent preparation'),(.866,'Mean'),(.947,'Matched after\nparent prep.')]:
        fig.text(x,.470,txt,ha='center',va='center',fontsize=7.45)
    save(fig,2)

def fig3():
    fig=figmm(132)
    xpos(fig,'a',.006,.986,f'First matches for {N[0]:,} tautomer queries (%)')
    fig.text(.698,.966,'First, ties included / unique first',ha='right',va='center',fontsize=7.45,color=DK)
    a=fig.add_axes([.108,.637,.592,.261])
    shade=colors.LinearSegmentedColormap.from_list('shortfall',['#993819','#E4A07E','#F5DDD0','#F9FAFB'],N=256)
    nums=np.array([[taut.loc[(s,j),'recall@1_excl']*100 for j in 'ABCDE'] for s in SCHEME])
    color_norm=colors.Normalize(30,100)
    im=a.imshow(nums,cmap=shade,norm=color_norm,aspect='auto',interpolation='none')
    a.set_yticks(range(6),NAMES)
    a.set_xticks(range(5),['A\nBoth raw','B\nIndex only','C\nBoth prepared','D\nLexical query','E\nAlternative index'])
    a.xaxis.tick_top()
    a.tick_params(axis='x',length=0,pad=3,labelsize=7.2)
    a.tick_params(axis='y',length=0,pad=5)
    a.set_xticks(np.arange(.5,5),minor=True)
    a.set_yticks(np.arange(.5,6),minor=True)
    a.grid(which='minor',color='white',lw=1)
    a.tick_params(which='minor',bottom=False,top=False,left=False)
    for sp in a.spines.values():
        sp.set_visible(False)
    for row,s in enumerate(SCHEME):
        for col,j in enumerate('ABCDE'):
            inc=taut.loc[(s,j),'recall@1']*100
            uniq=nums[row,col]
            a.text(col,row,f'{inc:.1f} / {uniq:.1f}',ha='center',va='center',fontsize=7.5,
                   color='white' if uniq<47 else BLACK)
    cbar=fig.add_axes([.318,.600,.361,.012])
    cb=fig.colorbar(im,cax=cbar,ticks=[30,50,75,100],orientation='horizontal')
    cb.outline.set_visible(False)
    cbar.tick_params(length=2,labelsize=7,pad=2)
    fig.text(.300,.605,'Unique first (%)',fontsize=7.45,ha='right',va='center')
    check=pd.read_csv(AF2/'results/controlled_checks.csv')
    fixed=check[check.B_unique_both].copy()
    mismatched=fixed[~fixed.C_fp_equal_canonical].copy()
    extra=pd.read_csv(AF2/'results/residual_mismatches.csv')
    cases=mismatched.merge(extra,on='lib_pos',validate='one_to_one')
    cases['limit']=cases.enum_alt_16.eq('MaxTautomersReached')
    cases['rescued']=cases.query_matches_fixed_256
    cases=cases.sort_values(['limit','rescued','C_replaced','lib_pos'])
    xpos(fig,'b',.73,.986,'ECFP4 mismatches')
    b=fig.add_axes([.800,.637,.181,.261])
    groups=[fixed,fixed[fixed.first_block_same==1],fixed[fixed.first_block_same==0]]
    for k,g in enumerate(groups):
        n=len(g)
        v=(~g.C_fp_equal_canonical).sum()
        u=v/n*100
        col=[GRAY,BLUE,RED][k]
        b.vlines(k,0,u,color=col,lw=1.5)
        b.scatter(k,u,s=29,color=col,zorder=3)
        b.text(k,u+.18,f'{v}/{n:,}',color=BLACK,ha='center',va='bottom',fontsize=7.2)
    b.set_xlim(-.55,2.55)
    b.set_ylim(0,2.63)
    b.set_yticks([0,1,2])
    b.set_xticks(range(3),['All','Same','Different'])
    b.set_ylabel('Pairs (%)',labelpad=3)
    b.set_xlabel('First InChIKey block',labelpad=5.5)
    xpos(fig,'c',.006,.530,f'All {len(cases)} mismatched pairs under rule C',9.0)
    lg=[Line2D([0],[0],marker='o',linestyle='',ms=5.0,mfc='white',mec=GRAY,label='Before (B)'),
        Line2D([0],[0],marker='s',linestyle='',ms=5.0,mfc=BLUE,mec=BLUE,label='After (C)')]
    fig.legend(handles=lg,ncol=2,loc='upper right',bbox_to_anchor=(.984,.534),handlelength=1,handletextpad=.4,columnspacing=1.4,borderaxespad=.15)
    c=fig.add_axes([.077,.091,.904,.327])
    first=int((~cases.limit).sum())
    second=first+int((cases.limit & ~cases.rescued).sum())+1
    last=len(cases)+1
    xx=np.arange(len(cases))+cases.limit.to_numpy(int)+cases.rescued.to_numpy(int)
    c.set_xlim(-.62,last+.62)
    c.set_ylim(-.25,10.6)
    c.set_yticks(range(0,11,2))
    c.set_ylabel('Replacements per ten',labelpad=3)
    c.set_xticks(xx,[str(row.lib_pos) for row in cases.itertuples()])
    c.tick_params(axis='x',labelrotation=0,labelsize=7.5,pad=3)
    for k,t in enumerate(c.get_xticklabels()):
        t.set_horizontalalignment('center')
        t.set_rotation_mode('anchor')
    c.set_xlabel('Index position of the query',labelpad=4.5)
    c.grid(axis='y',color=GRID,linewidth=.4)
    c.set_axisbelow(True)
    for x,row in zip(xx,cases.itertuples()):
        c.plot([x-.16,x+.16],[row.B_replaced,row.C_replaced],lw=1.15,color=DK,zorder=2)
        c.scatter([x-.16],[row.B_replaced],marker='o',fc='white',ec=GRAY,s=27,lw=.94,zorder=3)
        c.scatter([x+.16],[row.C_replaced],marker='s',fc=BLUE,ec='none',s=23,zorder=4)
    for x1,x2,lab in [(-.3,first-.7,'Fewer than 16 forms'),(first+.7,second-.7,'Distinct at 256'),(second+.7,last+.3,'Matched at 256')]:
        c.plot([x1,x2],[11.03]*2,color=DK,lw=.6,clip_on=False)
        c.text((x1+x2)/2,11.25,lab,ha='center',va='bottom',fontsize=8.0)
    c.text((first+1+last)/2,12.52,'Reached the 16-form limit',ha='center',va='bottom',fontsize=8.05)
    c.plot([first+.7,first+.7,last+.3,last+.3],[12.04,12.40,12.40,12.04],color=GRAY,lw=.5,clip_on=False)
    save(fig,3)

if __name__=='__main__':
    fig2()
    fig3()

