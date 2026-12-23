"""Figures 8 and 9. Read the final archived rankings and paired contrasts.

Run with --tokenizer pointing to the original ChemBERTa tokenizer.
No weights are required.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager as fm
from style8 import AF4, BLUE, RED, GRAY, GREEN, BLACK, figmm, label, save

R=AF4/'run'
D=AF4/'decision'/'run'
MONO='Consolas' if 'Consolas' in {x.name for x in fm.fontManager.ttflist} else 'DejaVu Sans Mono'
GREY_DARK='#454C51'
LIGHT='#D1D5D8'
def check_tokens(path,table):
    from tokenizers import Tokenizer
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    assert h==json.loads((R/'model_manifest.json').read_text(encoding='utf-8'))['model_files']['chem/tokenizer.json']
    tok=Tokenizer.from_file(str(path))
    pairs={}
    for side in 'PC':
        s=table.loc[('ChemBERTa',side)].query_string.iloc[0]
        fragment=next(f for f in ('n[nH]', '[nH]n') if s.count(f)==1)
        start=s.index(fragment)
        encoded=tok.encode(s)
        selected=tuple(i for i,(lo,hi) in zip(encoded.ids,encoded.offsets)
                       if lo>=start and hi<=start+len(fragment) and hi>lo)
        atoms=re.findall(r'\[[^\]]+\]|Br|Cl|%\d\d|.',s)
        assert ''.join(atoms)==s
        first=next(i for i in range(len(atoms)) if len(''.join(atoms[:i]))==start)
        pairs[side]=(fragment,selected,tuple(tok.token_to_id(a) for a in atoms[first:first+2]))
    return pairs

class Canvas:
    """Coordinates in millimetres from the top left, type in points."""
    def __init__(self,h):
        self.h=h
        self.f=figmm(h)
    def axis(self,x,y,w,h):
        return self.f.add_axes([x/178,1-(y+h)/self.h,w/178,h/self.h])
    def tx(self,x,y,s,fs=8,c=BLACK,align='left',bold=False,**kw):
        return self.f.text(x/178,1-y/self.h,s,va='center',ha=align,fontsize=fs,color=c,
                           weight='bold' if bold else 'normal',**kw)
    def panel(self,x,y,letter,title):
        label(self.f,letter,x/178,1-y/self.h)
        self.tx(x+5.6,y+2.15,title,8.5)
    def rect(self,x,y,w,h,color):
        self.f.add_artist(Rectangle((x/178,1-(y+h)/self.h),w/178,h/self.h,facecolor=color,
                                   linewidth=0,transform=self.f.transFigure,zorder=0))
    def marker(self,x,y,color,shape='o',size=4.5,fill=True,width=.7):
        self.f.add_artist(Line2D([x/178],[1-y/self.h],linestyle='none',marker=shape,
                          ms=size,mfc=color if fill else 'white',mec=color,mew=width,
                          transform=self.f.transFigure))
    def line(self,x1,y1,x2,y2,c=GRAY,width=.5):
        self.f.add_artist(Line2D([x1/178,x2/178],[1-y1/self.h,1-y2/self.h],
                          lw=width,c=c,transform=self.f.transFigure))
def signed(x):
    return ('0.00' if abs(x)<.005 else f'{x:+.2f}').replace('-','−')
def interval(ax,x,u,key,c,mark,fill=True,z=3,major=False):
    low,mean,high=[u[key+k] for k in ['_lo','','_hi']]
    assert low <= mean <= high
    ax.errorbar([x],[mean],yerr=[[mean-low],[high-mean]],fmt=mark,ms=6.1 if major else 4.5,elinewidth=1.35 if major else 1.04,
                color=c,mfc=c if fill else 'white',mec=c,mew=1.12 if major else .85,capsize=2.9 if major else 2.2,zorder=z)
def fig8(tokenizer=None):
    kt=pd.read_csv(R/'KAT5_example.csv').set_index(['model','form']).sort_index()
    assert kt['query'].unique().tolist()==['BDBMID730884']
    ID_PAIRS=check_tokens(tokenizer,kt)
    from style8 import AF2
    panel=pd.read_csv(AF2/'external/evidence/patent_rankings.csv.gz')
    cutoff=panel.loc[panel['query']==kt['query'].iloc[0],'query_nM'].item()/10
    paired=pd.read_csv(R/'queries.csv.gz').query("diff==1")
    q=paired.query("series=='patent'")
    for form,(fragment,_,_) in ID_PAIRS.items():
        assert kt.loc[('ChemBERTa',form)].query_string.unique().tolist()[0].count(fragment)==1
    t=pd.read_csv(R/'contrasts.csv').query("k==10").set_index(['series','scope','metric','model'])
    n=len(q)
    u=q[q.chem_collision==1]
    v=q[q.chem_collision==0]
    c=Canvas(148)
    c.panel(1.0,1.0,'a','KAT5 inhibitor, BindingDB 730884')
    # Pyrazole sequence and the two token-ID pairs.
    for x,s in [(13,'Drawing'),(37.5,'SMILES'),(61.2,'ChemBERTa'),(84.1,'Atom tokens')]:
        c.tx(x,9.3,s,7.5,align='center')
    for j,(side,(frag,pair,explicit)) in enumerate(ID_PAIRS.items()):
        y=14.2+j*4.6
        c.tx(13,y,['Parent','Canonical'][j],7.7,align='center')
        c.tx(37.5,y,frag,8.8,BLACK,'center',fontfamily=MONO)
        for x,ids,col in [(61.2,pair,BLUE),(84.1,explicit,GREEN)]:
            for scale,z in zip([-1,1],ids):
                c.tx(x+scale*3.2,y,str(z),8.6,col,'center',True,fontfamily=MONO)
    c.line(4.0,21.6,94.5,21.6,LIGHT,.55)
    c.tx(54.3,25.1,'Neighbour rank',7.7,align='center')
    c.tx(87.7,25.1,'Min. Kᵢ',7.6,align='center')
    c.tx(87.7,29.1,'(nM)',7.3,align='center')
    def xx(i):return 30.0+i*5.4
    for i in range(10): c.tx(xx(i),29.1,str(i+1),7.1,align='center')
    def rank_mark(x,y,value):
        if value<=cutoff:c.marker(x,y,RED,'D',4.2)
        elif value<=1000:c.marker(x,y,BLUE,'o',3.9)
        else:c.marker(x,y,'#959A9D','o',3.5,False,.7)
    for j,(method,name) in enumerate([('ECFP4','ECFP4'),('ChemBERTa','ChemBERTa'),
                                       ('ChemAtom','Atom tokens'),('MoLFormer','MoLFormer')]):
        yy=33.4+j*7.67
        c.tx(1.8,yy+1.65,name,7.4)
        for y,side in [(yy,'P'),(yy+3.3,'C')]:
            rows=kt.loc[(method,side)].sort_values('rank')
            assert list(rows['rank'])==list(range(1,11))
            assert np.array_equal((rows.nM<=cutoff).astype(int),rows.tenfold)
            c.tx(24.2,y,side,7.2,GREY_DARK,'center')
            for i,val in enumerate(rows.nM): rank_mark(xx(i),y,val)
            lo=rows.nM.min()
            c.tx(87.7,y,f'{lo:g}',7.6,RED if lo<=cutoff else BLACK,'center',lo<=cutoff)
    for x,s,value in [(3.7,f'≤{cutoff:g} nM',cutoff),(32,f'>{cutoff:g} to 1,000 nM',1000),(71,'>1,000 nM',1001)]:
        rank_mark(x,64.2,value); c.tx(x+2.4,64.2,s,7.3)
    # All rows use the same two disjoint ChemBERTa strata, irrespective of model.
    c.panel(98.8,1.0,'b','Active neighbours changed (%)')
    c.tx(159.2,8.6,'ChemBERTa sequences',7.5,align='center')
    c.line(141.9,11.1,176.6,11.1,GREY_DARK,.55)
    models=[('ECFP4','ECFP4'),('ECFP6','ECFP6'),('MACCS','MACCS'),
            ('ChemBERTa','ChemBERTa'),('ChemAtom','Atom tokens'),('MoLFormer','MoLFormer')]
    cm=LinearSegmentedColormap.from_list('blue',['#F5F7F8','#CCE1F2','#649CCA','#14497A'])
    for j,(dat,head) in enumerate([(q,'All pairs'),(u,'Identical'),(v,'Distinct')]):
        xc=132.6+17.6*j
        c.tx(xc,14.7,head,7.8,align='center')
        c.tx(xc,18.75,f'n = {len(dat):,}',7.2,GREY_DARK,'center')
        for i,(m,name) in enumerate(models):
            yy=21.95+5.95*i
            value=100*dat[m+'_changed'].mean()
            if j!=1:
                a=t.loc[('patent','distinct' if j==0 else 'separate','identity',m)]
                assert abs(a.estimate-value)<1e-6
            if j==0:c.tx(122.5,yy+2.83,name,7.7,align='right')
            c.rect(xc-8.65,yy,17.3,5.70,cm(value/100))
            c.tx(xc,yy+2.84,f'{value:.1f}',8.1,'white' if value>=75 else BLACK,'center')
    cb=c.axis(125.5,59.6,49.5,1.75)
    cb.imshow(np.linspace(0,1,200)[None,:],aspect='auto',extent=[0,100,0,1],cmap=cm)
    cb.set_xticks([0,25,50,75,100])
    cb.set_yticks([])
    cb.tick_params(axis='x',length=1.7,pad=1.5,labelsize=7)
    for s in cb.spines.values():s.set_visible(False)
    label(c.f,'c',1/178,1-69.0/c.h)
    c.tx(6.6,71.2,'Tenfold improvements missed relative to ECFP4',9.3,bold=True)
    methods=[('ChemBERTa','ChemBERTa',BLUE,'o',True),('ChemAtom','Atom tokens',GREEN,'D',True),
             ('ChemMean','All tokens',BLUE,'s',False),('MoLFormer','MoLFormer',RED,'o',True),
             ('MolCore','Interior tokens',RED,'s',False)]
    for (m,name,col,shape,fill),x in zip(methods,[19.4,51.9,82.8,111.7,144.3]):
        c.marker(x,78.1,col,shape,5.2,fill,1.05);c.tx(x+3.0,78.1,name,7.8)
    a=c.axis(16,83.2,160.9,51.6)
    a.set_ylim(-10,15);a.set_yticks([-10,-5,0,5,10,15]);a.set_xlim(-.48,2.48)
    a.set_ylabel('Miss rate difference (pp)',fontsize=8.4,labelpad=2.8)
    a.axhline(0,color=GRAY,lw=.7,ls=(0,(3,2)))
    a.tick_params(axis='x',length=0,pad=18)
    c.tx(13.2,139.1,'Δ (pp)',7.1,align='right')
    series=[]
    for i,(coh,title) in enumerate([('initial','Initial ChEMBL'),('additional','Additional ChEMBL'),('patent','Patents')]):
        eligible=paired.loc[(paired.series==coh)&(paired.available==1)]
        def rate(model):
            return 100*(1-eligible[[model+'_hitP',model+'_hitC']].to_numpy().mean())
        for j,(m,name,col,shape,fill) in enumerate(methods):
            z=t.loc[(coh,'distinct','miss',m)]
            assert len(eligible)==z.queries and abs(z.delta-(rate(m)-rate('ECFP4')))<1e-6
            x=i+(j-2)*.166
            interval(a,x,z,'delta',col,shape,fill,major=True)
            c.tx(16+(x+.48)/2.96*160.9,139.1,signed(z.delta),7.25,col,'center')
        series.append(f'{title}  (n = {int(z.queries):,})')
    a.set_xticks(range(3),series,fontsize=8.45)
    save(c.f,8)

def fig9():
    b=pd.read_csv(D/'budget.csv').set_index(['series','scope','k','method'])
    s=pd.read_csv(D/'sensitivity.csv').set_index(['series','scope','method','test'])
    lists=pd.read_csv(D/'lists.csv.gz').query("series=='patent' and k==10 and method=='OtherForm'")
    assert (lists.groupby('qid').size()==2).all()
    def row(m='OtherForm',k=10,scope='all'):
        return b.loc[('patent',scope,k,m)]
    c=Canvas(144)
    label(c.f,'a',1/178,1-1/c.h)
    c.tx(6.6,3.2,'Tenfold improvement in the top ten',9.3,bold=True)
    c.tx(71.2,10.2,'ECFP4 with two places for the other drawing',8.2,align='center')
    # n counts directed lists. The two starting drawings for each query are paired.
    for i,(lab,z) in enumerate([('All',row()),('Unique first',row(scope='first')),
                                ('Untied',s.loc[('patent','all','OtherForm','no_ties')])]):
        n=int(z.n if i==2 else z.lists)
        base=int(z.base if i==2 else z.base_n)
        hit=int(z.hit if i==2 else z.hit_n)
        assert n==2*z.queries
        gained,lost=int(z.gain),int(z.loss)
        common=base-lost
        neither=n-base-gained
        assert common+gained==hit
        cells=[[neither,gained],[lost,common]]
        if i<2:
            observed=lists if i==0 else lists[lists['first']==1]
        else:
            edges=pd.read_csv(D/'edges.csv.gz').query("method=='OtherForm'")
            directed=lists.merge(edges[['qid','side','clear']],on=['qid','side'],validate='one_to_one')
            observed=directed[directed.groupby('qid').clear.transform('min')==1]
        assert pd.crosstab(observed.base,observed.hit).values.tolist()==cells
        # Three paired count matrices. The unique-first analysis is larger.
        focal=i==1
        x,w,h=[(14.0,13.4,11.0),(44.5,24.4,18.0),(96.8,13.4,11.0)][i]
        y0=45.3
        if focal:
            c.tx(x+w,16.6,lab+'  ·  '+f'{n:,} lists',9.0,align='center',bold=True)
        else:
            c.tx(x+w,19.6,lab,8.35,align='center',bold=True)
            c.tx(x+w,24.4,f'{n:,} lists',7.6,GREY_DARK,'center')
        for t,st in enumerate(['Miss','Hit']):
            c.tx(x+(t+.5)*w,y0-h-3.6,st,8.35 if focal else 7.4,align='center')
            if i==0:c.tx(12.55,y0+(t-.5)*h,st,7.5,align='right')
            for j in [0,1]:
                color=('#E8EBED' if t==j else 
                       (BLUE if j else RED) if focal else ('#BFD8ED' if j else '#F3D2C4'))
                c.rect(x+j*w+.15,y0+(t-1)*h+.15,w-.3,h-.3,color)
                val=cells[t][j]
                xc,yc=x+(j+.5)*w,y0+(t-.5)*h
                if focal and t!=j:
                    c.tx(xc,yc-2.1,f'{val:,}',16,'white','center',True)
                    c.tx(xc,yc+4.1,'gained' if j else 'lost',7.9,'white','center')
                else:
                    c.tx(xc,yc,f'{val:,}',11.2 if focal else 8.35,BLACK,'center',t!=j)
    c.tx(2.65,45.3,'ECFP4 alone',7.6,align='center',rotation=90)
    for col,txt,x in [('#BFD8ED','Gained',26.7),('#F3D2C4','Lost',55.7),('#E8EBED','Unchanged',81.7)]:
        c.rect(x,68.3,4,2.9,col);c.tx(x+5.4,69.75,txt,7.8)
    c.panel(128.2,1,'b','Review budget')
    a=c.axis(140.7,10.8,35.8,39.0)
    a.set_ylim(-1.50,2.48);a.set_yticks([-1,0,1,2])
    a.set_xlim(-.50,2.5)
    a.axhline(0,color=GRAY,ls=(0,(3,2)),lw=.7)
    a.set_ylabel('Success rate difference (pp)',labelpad=2.4,fontsize=7.5)
    for i,k in enumerate([5,10,20]):
        z=row(k=k)
        assert z.lists==len(lists)
        interval(a,i,z,'net',BLUE if i==1 else GREY_DARK,'o',i==1)
    a.set_xticks([0,1,2],['4 + 1','8 + 2','16 + 4'])
    a.set_xlabel('Places per drawing',labelpad=2.5,fontsize=7.7)
    c.panel(1,80.2,'c','Source of the final two neighbours')
    methods=['OtherForm','ECFP6','MACCS','ChemBERTa','MoLFormer']
    a=c.axis(15.5,96.8,87.7,38.5)
    for k,col,shape,delta,title,x0 in [
            ('net',BLUE,'o',-.13,'vs ECFP4 alone',11.1),
            ('cf',RED,'D',.13,'vs similarity-matched random selection',44.6)]:
        c.marker(x0,90.4,col,shape,4.0)
        c.tx(x0+2.85,90.4,title,7.55)
        for i,m in enumerate(methods):
            z=row(m=m);assert z.lists==len(lists)
            interval(a,i+delta,z,k,col,shape,True)
    a.axhline(0,color=GRAY,ls=(0,(3,2)),lw=.7)
    a.set_xlim(-.55,4.55);a.set_ylim(-4,2.48);a.set_yticks([-4,-3,-2,-1,0,1,2])
    a.set_ylabel('Success rate difference (pp)',labelpad=3,fontsize=7.7)
    a.set_xticks(range(5),['Other form','ECFP6','MACCS','ChemBERTa','MoLFormer'],fontsize=7.3)
    a.tick_params(axis='x',length=0,pad=4.6)
    c.panel(109.6,67.0,'d','Net gains by patent assay')
    p=lists.groupby('assay').agg(n=('qid','size'),gain=('gain','sum'),loss=('loss','sum'))
    p['net']=p.gain-p.loss
    h=p.loc[p.net.idxmax()]
    points=p.groupby(['n','net']).size().rename('count').reset_index()
    a=c.axis(121.7,76.8,54.8,53.7)
    a.set_xscale('log');a.set_xlim(1.1,2250);a.set_ylim(-4.8,19.8)
    a.axhline(0,color='#AEB4B8',lw=.7)
    a.scatter(points.n,points.net,s=points['count']*11.5,
              color=np.where(points.net==0,'#AAB1B7',np.where(points.net>0,BLUE,RED)),
              linewidths=.48,edgecolors='white',zorder=3)
    a.set_yticks([-4,0,5,10,15])
    a.set_xticks([2,10,100,1000],['2','10','100','1,000']);a.minorticks_off()
    a.set_xlabel('Lists per assay (log scale)',fontsize=7.6,labelpad=2.9)
    a.set_ylabel('Successful lists gained − lost',fontsize=7.7,labelpad=2.4)
    a.annotate(f"{h.name.split('_')[0]}\n{h.gain} gains, {h.loss} losses",xy=(h.n,h.net),xytext=(1.6,17.7),
               va='top',ha='left',linespacing=1.36,fontsize=7.6,
               arrowprops=dict(arrowstyle='-',color=GREY_DARK,lw=.65,shrinkA=2,shrinkB=2.8))
    a.text(1.65,8.5,'Assays',fontsize=7.2,va='center')
    for x,n0 in [(14,1),(51,5),(260,14)]:
        a.scatter(x,8.5,s=11.5*n0,color='#AAB1B7',linewidth=.48,edgecolor='white')
        a.annotate(str(n0),xy=(x,8.5),xytext=(1.7*np.sqrt(n0)+1.6,0),textcoords='offset points',
                   fontsize=7.1,va='center',ha='left')
    save(c.f,9)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer',type=Path,required=True)
    args=p.parse_args()
    fig8(args.tokenizer)
    fig9()
