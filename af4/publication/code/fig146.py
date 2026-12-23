"""Paired chemistry views for the assay and structural comparisons.
Run with python code/fig146.py from the publication project root.
All molecules use the frozen 2D depictions in schro/art, with coordinates from
Schrodinger. No minimisation, docking, or re-standardisation is performed here.
"""
import sys,io
from style8 import *
import pandas as pd
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.ticker import NullLocator,FixedLocator
sys.path.insert(0,str(ROOT/'schro'))
from place import place,fit
R=AF2/'results'
E=AF2/'external/evidence'
MOLECULES=[]
dark='#41484D'
faint='#D9DDE0'
def txt(f,x,y,s,sz=8,ha='left',co=BLACK,b=False,**k):
    return f.text(x,y,s,ha=ha,va='center',fontsize=sz,fontweight='bold' if b else 'normal',color=co,**k)
def panel(f,x,y,letter,title):
    txt(f,x,y,letter,11,b=True)
    txt(f,x+.030,y,title,8.5)
def mol(name,left,bottom,right,top,grp=1,cap=20):
    MOLECULES.append((name,(left,bottom,right,top),grp,cap))
def produce(f,n):
    nm=f'Figure_{n:02}' if isinstance(n,int) else n
    buf=io.BytesIO()
    f.savefig(buf,format='pdf',dpi=600,metadata={'CreationDate':None,'ModDate':None,'Creator':'Matplotlib'})
    plt.close(f)
    with fitz.open(stream=buf.getvalue(),filetype='pdf') as pdf:
        page=pdf[0];w=page.rect.width;h=page.rect.height
        rects={k:(w*x0,h*(1-y1),w*x1,h*(1-y0)) for k,(x0,y0,x1,y1),g,m in MOLECULES}
        scales={}
        for name,_,grp,cap in MOLECULES:
            scales[grp]=min(scales.get(grp,cap),cap,fit(name,rects[name]))
        print(nm,'median bonds, pt', {k:round(v,2) for k,v in scales.items()})
        for name,_,grp,_ in MOLECULES:
            place(page,name,rects[name],scales[grp])
        path=OUT/(nm+'.pdf')
        pdf.save(path,garbage=4,deflate=True,no_new_id=True)
    MOLECULES.clear()
    export_pdf(path)
def case():
    a=pd.read_csv(R/'case_ranking.csv').query("query=='CHEMBL184913'")
    c=a.pivot(index='candidate',columns='form',values=['rank','score','nM'])
    t='CHEMBL186618'
    c.attrs['query_nm']=a.query_nM.iloc[0]
    return c,t
def rankplot(ax,c,t,large=False):
    # The plotted domain is the union of the two top tens.
    ax.set(xlim=(-.18,1.18),ylim=(15.65,.28))
    ax.axis('off')
    ax.fill_between([-.046,1.046],.48,10.5,color='#F0F4F8',lw=0)
    ax.plot([-.046,1.046],[10.5]*2,linestyle=(0,(3,2)),lw=.8,c='#738393')
    for k,row in c['rank'].iterrows():
        if k==t or min(row.P,row.C)>10:continue
        ax.plot([0,1],[row.P,row.C],c='#9EABB4',lw=.77,marker='o',ms=3.0,markeredgewidth=0)
    e=c['rank'].loc[t]
    ax.plot([0,1],[e.P,e.C],c=RED,marker='o',ms=6.6 if large else 6.0,lw=2.15,zorder=4)
    for x,ha,v,hi in [(0,'right','Parent',e.P),(1,'left','Canonical',e.C)]:
        ax.text(x,-.64,v,ha='center',va='center',fontsize=9.3 if large else 9.2)
        for r in (1,5,10,15,int(hi)):
            ax.text(x+(.085 if x else -.085),r,str(r),ha=ha,va='center',color=RED if r==hi else dark,weight='bold' if r==hi else 'normal',fontsize=(12.0 if large else 13) if r==hi else 8.4)
    if not large:
        ax.annotate(f"{c.nM.P.loc[t]:g} nM analogue",xy=(.68,e.P+.68*(e.C-e.P)),xytext=(.34,14.57),va='center',ha='center',color=RED,fontsize=9.0,weight='bold',arrowprops={'arrowstyle':'-','color':RED,'lw':.8,'shrinkB':2})
def figure1():
    c,t=case()
    f=figmm(151)
    potency=c.nM.P.loc[t]; query_nm=c.attrs['query_nm']
    panel(f,.006,.974,'a',f'PDGFRβ inhibitor CHEMBL184913     IC$_{{50}}$ = {query_nm:g} nM')
    for x,name,v in [(.248,'f1_p','Prepared parent'),(.747,'f1_c','Canonical tautomer')]:
        txt(f,x,.928,v,8.3,'center')
        mol(name,x-.231,.629,x+.231,.907)
    panel(f,.006,.586,'b','Analogue CHEMBL186618')
    mol('f1_hit',.012,.402,.396,.565,2)
    txt(f,.206,.385,f'IC$_{{50}}$ = {potency:g} nM  ({query_nm/potency:g}-fold more potent)',8.0,'center',RED,True)
    panel(f,.430,.586,'c',f'Neighbour rank of the {potency:g} nM analogue')
    rankplot(f.add_axes([.436,.04,.553,.478]),c,t)
    panel(f,.006,.328,'d','ECFP4 Tanimoto similarity')
    ax=f.add_axes([.084,.078,.286,.215])
    x=c['score'].P;y=c['score'].C
    tx,ty=[c['score'][v][c['rank'][v].eq(10)].iloc[0] for v in 'PC']
    ax.set(xlim=(.26,.83),ylim=(.26,.83),xticks=[.3,.4,.5,.6,.7,.8],yticks=[.3,.5,.7],xlabel='Parent',ylabel='Canonical')
    ax.add_patch(Rectangle((tx,ty),1-tx,1-ty,facecolor='#E5EFF8',lw=0))
    ax.axvline(tx,lw=.68,color=GRAY,ls=(0,(3,2)));ax.axhline(ty,lw=.68,color=GRAY,ls=(0,(3,2)))
    ax.plot([.26,.83],[.26,.83],lw=.65,color='#AAB1B7',zorder=1)
    ax.scatter(x,y,s=12,c=BLUE,alpha=.87,lw=.35,ec='white',zorder=3)
    ax.scatter(x.loc[t],y.loc[t],s=28,c=RED,marker='D',lw=.6,ec='white',zorder=4)
    ax.annotate(f'{potency:g} nM',xy=(x.loc[t],y.loc[t]),xytext=(.642,.410),fontsize=7.8,color=RED,ha='left',va='center',arrowprops=dict(arrowstyle='-',color=RED,lw=.8,shrinkB=3))
    ax.text(.284,.780,f'n = {len(c)}',fontsize=7.2,va='center')
    produce(f,1)
def figure4():
    d=pd.read_csv(R/'deposited_checks.csv').query('unique == True')
    t=d.loc[d.strict].copy()
    pair=t[t.chembl_id.eq('CHEMBL4916535')].iloc[0]
    f=figmm(125)
    panel(f,.006,.969,'a','Two deposited forms')
    txt(f,.036,.916,'CHEMBL4916535',8.1)
    for k,(name,src) in enumerate([('f4_z','ZINC via MOSES'),('f4_c','ChEMBL 37')]):
        y=.803-.410*k
        txt(f,.181,y,src,8.4,'center')
        mol(name,.008,y-.270,.355,y-.024,1,17.5)
    panel(f,.377,.969,'b','Contribution of the strict subset')
    ax=f.add_axes([.402,.684,.583,.238]);ax.set(xlim=(0,1),ylim=(-.2,2.8));ax.axis('off')
    for y,lab,k,n in [(2.0,'Query pairs',len(t),len(d)),(1.,'Replaced before',t.replaced.sum(),d.replaced.sum()),(.0,'Replaced after',t.std_replaced.sum(),d.std_replaced.sum())]:
        ax.text(.0,y+.28,lab,ha='left',va='center',fontsize=7.6)
        ax.barh(y+.28,.397,left=.222,height=.38,color='#E1E5E9',lw=0)
        ax.barh(y+.28,.397*k/n,left=.222,height=.38,color=BLUE,lw=0)
        ax.text(.68,y+.28,f'{100*k/n:.1f}%',ha='left',va='center',fontsize=9.2,weight='bold',color=BLUE)
        ax.text(1,y+.28,f'{k:,}/{n:,}',ha='right',va='center',fontsize=7.8,color=dark)
    panel(f,.377,.622,'c',f'Replacements before processing in {len(t)} strict pairs')
    ax=f.add_axes([.450,.107,.530,.463])
    ax.set(xlim=(-.60,10.64),ylim=(0,33),xticks=np.arange(11),yticks=[0,10,20,30],xlabel='Neighbours replaced per ten',ylabel='Query pairs')
    for n,block in t.groupby('replaced'):
        block=block.sort_values(['std_replaced','chembl_id'])
        for j,row in enumerate(block.itertuples(),1):
            if row.chembl_id=='CHEMBL4916535':
                ax.scatter(n,j,s=23,c=BLACK,lw=0,marker='s',zorder=4)
            elif row.std_replaced:
                ax.scatter(n,j,s=26,c=RED,marker='D',ec='white',lw=.4,zorder=4)
                ax.text(n,j+1.24,str(row.std_replaced),ha='center',va='bottom',color=RED,fontsize=7.4,weight='bold')
            else:ax.scatter(n,j,s=12.0,c=BLUE,lw=0,zorder=3)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#E1E4E7',lw=.46)
    ax.text(.01,.967,'After processing',va='top',fontsize=7.8,transform=ax.transAxes)
    ax.scatter([.022],[.852],s=14,c=BLUE,lw=0,transform=ax.transAxes)
    ax.text(.056,.852,'0 replaced',fontsize=7.1,transform=ax.transAxes,va='center')
    ax.scatter([.022],[.775],s=16,c=RED,lw=0,marker='D',transform=ax.transAxes)
    values=[str(v) for v in sorted(t.loc[t.std_replaced.gt(0),'std_replaced'].unique())]
    legend=', '.join(values[:-1])+' or '+values[-1] if len(values)>1 else ', '.join(values)
    ax.text(.056,.775,legend,fontsize=7.1,transform=ax.transAxes,va='center')
    produce(f,4)

def patents():
    q=pd.read_csv(E/'patent_rankings.csv.gz')
    q=q[q.unique_first.eq(1)&q.available.eq(1)&q.fp_changed.eq(1)].copy()
    for k in 'PC':
        q['r'+k]=q.query_nM/q['best_'+k]
    assert np.array_equal(((q.rP>=10)^(q.rC>=10)).astype(int).values,q.switch.values)
    return q.set_index('query')
def figure6():
    q=patents()
    k=q.loc['BDBMID730884']
    hit=pd.read_csv(E/'KAT5_ranks.csv').query("analogue=='BDBMID730882'").set_index('form')
    f=figmm(154)
    panel(f,.006,.975,'a','KAT5 inhibitor 730884     $K_\\mathrm{i}$ = ' + f'{k.query_nM:g} nM')
    panel(f,.675,.975,'b','Analogue 730882')
    mol('f6_p',.010,.771,.325,.936)
    mol('f6_c',.344,.771,.659,.936)
    mol('f6_hit',.678,.771,.993,.936)
    for x,v in [(.167,'Parent'),(.501,'Canonical tautomer')]:
        txt(f,x,.744,v,7.9,'center')
    txt(f,.835,.744,'$K_\\mathrm{i}$ = ' + f"{hit.Ki_nM.iloc[0]:g} nM     Rank {hit.loc['P','rank']} → {hit.loc['C','rank']}" ,7.9,'center',RED,True)
    panel(f,.006,.680,'c',f'Best potency relative to the query   (n = {len(q)})')
    ax=f.add_axes([.084,.286,.507,.356])
    ax.set_xscale('log');ax.set_yscale('log')
    ax.set(xlim=(.1,1300),ylim=(.1,1300),xlabel='Parent  (fold improvement)',ylabel='Canonical  (fold improvement)')
    for a in [ax.xaxis,ax.yaxis]:
        a.set_major_locator(FixedLocator([.1,1,10,100,1000]))
        a.set_major_formatter(mpl.ticker.FixedFormatter(['0.1','1','10','100','1,000']))
        a.set_minor_locator(NullLocator())
    ax.axhline(10,ls=(0,(3,2)),lw=.7,c=GRAY)
    ax.axvline(10,ls=(0,(3,2)),lw=.7,c=GRAY)
    ax.plot([.1,1300],[.1,1300],lw=.55,c='#AAB1B7',zorder=1)
    for mask,col,ms,mk in [(q.switch==0,'#77828A',11,'o'),((q.rP<10)&(q.rC>=10),BLUE,24,'^'),((q.rP>=10)&(q.rC<10),RED,24,'v')]:
        ax.scatter(q.rP[mask],q.rC[mask],s=ms,c=col,edgecolor='white',lw=.26,alpha=.55 if mk=='o' else .95,marker=mk,zorder=2 if mk=='o' else 3)
    n=pd.crosstab(q.rP>=10,q.rC>=10)
    for x,y,t,col,ha in [(.148,700,f'Canonical only  {n.loc[False,True]}',BLUE,'left'),(16.0,700,f'Both  {n.loc[True,True]}',dark,'left'),(6.7,.165,f'Neither  {n.loc[False,False]}',dark,'right'),(925,.165,f'Parent only  {n.loc[True,False]}',RED,'right')]:
        ax.text(x,y,t,color=col,ha=ha,va='center',fontsize=8.2,weight='bold',zorder=6)
    ax.scatter(k.rP,k.rC,facecolor='none',edgecolor=BLACK,s=52,lw=.93,zorder=5)
    ax.annotate('KAT5',xy=(k.rP,k.rC),xytext=(.16,73),ha='left',va='center',fontsize=8.1,arrowprops=dict(arrowstyle='-',color=dark,lw=.6,shrinkB=4))
    panel(f,.622,.680,'d',f'Active counts in {q.switch.sum()} discordant queries')
    s=q[q.switch.eq(1)]
    g=s.groupby(['active_P','active_C']).size()
    ax=f.add_axes([.705,.314,.263,.294])
    ax.set(xlim=(2.5,10.5),ylim=(2.5,10.5),xticks=range(3,11),yticks=range(3,11),xlabel='Active neighbours, parent',ylabel='Active neighbours, canonical')
    ax.set_aspect('equal',adjustable='box')
    ax.tick_params(length=0,pad=3)
    for spine in ax.spines.values():spine.set_visible(False)
    for i in range(3,11):
        for j in range(3,11):
            z=g.get((i,j),0)
            c=('#EFD8C9' if i==j else '#F3F4F5') if not z else (RED if i==j else '#DBE9F6')
            ax.add_patch(Rectangle((i-.5,j-.5),1,1,ec='white',lw=.9,fc=c))
            if z:ax.text(i,j,str(z),ha='center',va='center',color='white' if i==j else BLACK,weight='bold' if i==j else 'normal',size=8.4)
    txt(f,.836,.629,f'{(s.active_P==s.active_C).sum()} with equal counts',8.3,'center',RED,True)
    panel(f,.006,.180,'e','Change in active identities')
    txt(f,.365,.180,'Changed / total',7.7,'center')
    txt(f,.596,.180,'Changed (%)',7.7,'center')
    txt(f,.975,.180,'Rate, %  (95% interval)',7.7,'right')
    d=pd.read_csv(E/'paired_results.csv').query("series=='patent' and metric=='active_change' and condition=='top10'").set_index('subset')
    ax=f.add_axes([.477,.037,.242,.116]);ax.set(xlim=(0,10),ylim=(3.5,-.5),yticks=[],xticks=range(0,11,2))
    ax.spines['left'].set_visible(False);ax.grid(axis='x',color=faint,lw=.45);ax.tick_params(length=2)
    for i,(key,lab) in enumerate([('all','All eligible queries'),('new_accession','New targets'),('conservative','Conservative panels'),('same_key_clear10','Same InChIKey, untied')]):
        z=d.loc[key];col=BLUE if i==0 else dark
        ax.plot([z.lo,z.hi],[i,i],lw=1.05,c=col)
        ax.plot([z.estimate],[i],marker='o',ms=4.2,color=col,mec='white',mew=.5)
        y=.153-(i+.5)*.029
        txt(f,.036,y,lab,7.7)
        txt(f,.365,y,f'{z.left:,.0f}/{z.n:,.0f}',7.7,'center')
        txt(f,.975,y,f'{z.estimate:.2f}  ({z.lo:.2f}–{z.hi:.2f})',7.7,'right',col)
    produce(f,6)
def figureS8():
    q=patents()
    s=pd.read_csv(E/'patent_structures.csv.gz',low_memory=False)
    f=figmm(187)
    for j,(hit,ref) in enumerate([(774732,774793),(774854,774853)]):
        row=q.loc['BDBMID'+str(hit)]
        a=s[s.assay==row.assay].set_index('compound')
        pot=row.query_nM
        target='BDBMID'+str(ref)
        current=a.loc[target,'nM']
        form=next(side for side in 'PC' if target in row[side+'_ids'].split('|')[:10])
        rk=row[form+'_ids'].split('|').index(target)+1
        y=.981-.498*j
        panel(f,.006,y,'ac'[j],f'HDAC8 inhibitor {hit}     IC$_{{50}}$ = {pot:g} nM')
        panel(f,.668,y,'bd'[j],f'Analogue {ref}     {current} nM')
        for ix,(suffix,label1) in enumerate([('p','Prepared parent'),('c','Canonical tautomer'),('hit',f'Rank {rk} with '+('parent' if form=='P' else 'canonical')+' query')]):
            x=.168+ix*.332
            mol(f'hdac{j+1}_'+suffix,x-.157,y-.200,x+.157,y-.024,1 if ix<2 else j+2)
            txt(f,x,y-.210,label1,7.9,'center',RED if ix==2 else BLACK)
        for pos,mode in enumerate('PC'):
            h=a.loc[row[mode+'_ids'].split('|')[:10]].copy()
            assert len(h)==10
            best=h.nM.min()
            if mode==form:assert h.index[rk-1]=='BDBMID'+str(ref) and h.nM.iloc[rk-1]==current
            # Make the list containing the qualifying analogue wider, keeping the y scale fixed.
            wP=.525 if form=='P' else .285
            xl=.091 if pos==0 else .173+wP
            ax=f.add_axes([xl,y-.420,wP if pos==0 else .810-wP,.159])
            ax.set_yscale('log')
            ax.set(xlim=(.45,10.55),ylim=(8,4000),xticks=np.arange(1,11),yticks=[10,100,1000],yticklabels=['10','100','1,000'],xlabel='Neighbour rank')
            ax.yaxis.set_minor_locator(NullLocator())
            if pos==0:ax.set_ylabel('IC$_{50}$ (nM)')
            ax.axhline(1000,ls=(0,(3,2)),lw=.7,color=GRAY)
            ax.axhline(pot/10,ls=(0,(3,2)),lw=.8,color=RED)
            ax.set_title(('Parent' if mode=='P' else 'Canonical')+f'     Lowest IC$_{{50}}$ = {best:g} nM',pad=4,fontsize=8.1)
            for t,val in enumerate(h.nM,1):
                success=val<=pot/10
                ax.scatter(t,val,c=RED if success else BLUE if val<=1000 else 'white',ec=RED if success else BLUE if val<=1000 else dark,marker='D' if success else 'o',s=35 if success else 16,lw=.7,zorder=3)
                if success:
                    shift=-1 if t>7 else 1
                    ax.annotate(f'{val:g} nM',xy=(t,val),xytext=(t+(.44 if shift<0 else .71)*shift,63),ha='right' if shift<0 else 'left',va='center',fontsize=8.1,weight='bold',color=RED,arrowprops=dict(arrowstyle='-',color=RED,lw=.70,shrinkB=4))
    produce(f,'Figure_S8')
if __name__=='__main__':
    figure1()
    figure4()
    figure6()
    figureS8()

