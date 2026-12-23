"""Draw the held-out assay validation from the paired results."""
from pathlib import Path
import io
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D
from PIL import Image
p=Path(__file__).resolve().parents[1];o=p/'output';figdir=p/'figures';figdir.mkdir(exist_ok=True)
s=pd.read_csv(o/'switches.csv');s['parent']=s.nM/s.ECFP4_Pvalue;s['canonical']=s.nM/s.ECFP4_Cvalue
s=s.sort_values(['ECFP4_hitC','canonical'],ascending=False).reset_index(drop=True)
a=pd.read_csv(o/'methods.csv').query("scenario=='run' and cohort=='heldout'");b=pd.read_csv(o/'budget.csv')
if s.empty:
 raise ValueError('A switch panel is required for this graph.')
ties=pd.read_csv(p/'metrics/run/boundary_ties.csv')
ties=ties.loc[ties.primary.eq(1)&ties.switch.eq(1)].copy()
ties['cid']=ties.compound.str.extract(r'(\d+)$')[0].astype(int)
assert set(s.cid)==set(ties.cid)
sensitive=set(ties.loc[ties.forced_switch.eq(0),'cid'])
labels=[]
for condition,title in [('paired_models','Different inputs'),('all_opportunity','All opportunities')]:
 totals=a.loc[a.analysis.eq(condition),'queries'].unique()
 assert len(totals)==1
 labels.append(f'{title}\n{int(totals[0]):,} queries')
c0='#262d34';blue='#155985';red='#b24922';gray='#65737f';line='#d8dee2'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,'axes.linewidth':.68,'axes.edgecolor':c0,'text.color':c0,'axes.labelcolor':c0,'xtick.color':c0,'ytick.color':c0,'pdf.fonttype':42,'xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.6,'ytick.major.width':.6,'axes.spines.top':False,'axes.spines.right':False,'mathtext.default':'regular'})
fig=plt.figure(figsize=(7.2,5.46))
def head(x,y,label,title):
 fig.text(x,y,label,va='baseline',weight='bold',size=12);fig.text(x+.037,y,title,va='baseline',weight='bold',size=9.2)
head(.01,.954,'a','Best improvement among ten neighbours')
head(.645,.954,'b','Tenfold retrieval by query')
u=fig.add_axes([.113,.555,.407,.30]);u.set(xscale='log',xlim=(1.55,139),ylim=(len(s)-.45,-.55))
u.spines['left'].set_visible(False);u.tick_params(axis='y',length=0,pad=4)
u.set_yticks(range(len(s)),[str(i)+('*' if i in sensitive else '') for i in s.cid])
u.set_xticks([2,5,10,20,50,100],['2','5','10','20','50','100']);u.xaxis.set_minor_locator(mt.NullLocator())
u.axvline(10,color=c0,ls=(0,(3,2)),lw=.9,zorder=0)
for j,row in s.iterrows():
 u.plot([row.parent,row.canonical],[j]*2,color='#8d999e',lw=1.3,zorder=1)
 u.plot(row.parent,j,marker='o',color=blue,ms=5.1,mec='white',mew=.4,zorder=2)
 u.plot(row.canonical,j,marker='s',color=red,ms=4.7,mec='white',mew=.4,zorder=2)
u.set_xlabel('Query IC$_{50}$ / lowest retrieved IC$_{50}$ (fold)',labelpad=3)
fig.text(.067,.881,'MID',ha='center',size=7.8,color=gray)
for x,mark,hue,name in [(.161,'o',blue,'Parent (P)'),(.330,'s',red,'Canonical (C)')]:
 fig.add_artist(Line2D([x],[.887],marker=mark,markersize=5.1,mec='white',mew=.4,transform=fig.transFigure,color=hue))
 fig.text(x+.014,.881,name,size=8)
fig.text(.580,.895,'Active',size=7.7,ha='center');fig.text(.580,.870,'P / C',size=7.5,ha='center',color=gray)
m=fig.add_axes([.650,.555,.341,.30]);m.set(xlim=(-.5,6.35),ylim=(len(s)-.45,-.55));m.axis('off')
for j,row in s.iterrows():
 u.text(1.145,j,'%d / %d'%(row.ECFP4_activeP,row.ECFP4_activeC),transform=u.get_yaxis_transform(),ha='center',va='center',fontsize=7.6)
for k,n in enumerate(['ECFP4','ChemBERTa','MoLFormer']):
 x=.47+k*2.43
 m.text(x,-1.49,n,ha='center',size=7.6)
 for dx,side in [(-.39,'P'),(.39,'C')]:
  m.text(x+dx,-.91,side,ha='center',color=gray,size=7.5)
  v=s[n+'_hit'+side].values
  m.scatter(np.repeat(x+dx,len(s)),range(len(s)),s=48,c=np.where(v==1,c0,'white'),edgecolors=np.where(v==1,c0,'#a3b0b9'),marker='s',lw=.7)
for j in [1.69,4.12]:m.axvline(j,color=line,lw=.55)
for x,clr,name in [(.703,c0,'Hit'),(.803,'white','Miss')]:
 fig.add_artist(Line2D([x],[.523],marker='s',ms=6.3,mew=.6,mec=c0,transform=fig.transFigure,color=clr));fig.text(x+.017,.516,name,size=8)
head(.01,.408,'c','Retrieval by review depth')
head(.474,.408,'d','Difference from ECFP4')
v=fig.add_axes([.086,.112,.31,.238])
for k,n,mark,clr in [(0,'ECFP4','o',c0),(1,'ChemBERTa','s',blue),(2,'MoLFormer','^',red)]:
 t=b[b.method==n]
 v.plot(t.depth,t.pct,marker=mark,color=clr,mfc=clr if k!=1 else 'white',ms=4.3,lw=1.15,ls=['-','--',':'][k],label=n)
v.set(xlim=(3.7,21.5),ylim=(19.5,47.7),xticks=[5,10,20],yticks=[20,30,40],xlabel='Number of neighbours',ylabel='Tenfold hits (%)')
v.legend(loc='upper left',bbox_to_anchor=(-.02,1.04),frameon=False,fontsize=7.2,labelspacing=.34,handlelength=1.7,handletextpad=.55)
w=fig.add_axes([.688,.112,.282,.239]);w.axvline(0,color=gray,lw=.65,zorder=0)
for j,cond in enumerate(['paired_models','all_opportunity']):
 for dy,method,mark,clr in [(-.145,'ChemBERTa','s',blue),(.145,'MoLFormer','^',red)]:
  d=a[(a.analysis==cond)&(a.method==method)].iloc[0]
  w.errorbar(d.delta_pct,j+dy,xerr=[[d.delta_pct-d.delta_lo],[d.delta_hi-d.delta_pct]],fmt=mark,ms=4.6,color=clr,mfc=clr if mark=='^' else 'white',capsize=2.5,lw=1.05)
w.set(xlim=(-16,4),ylim=(1.44,-.44),xticks=[-15,-10,-5,0],xlabel='Difference (percentage points)')
w.set_yticks([0,1],labels);w.tick_params(axis='y',length=0,pad=5,labelsize=7.7)
w.spines['left'].set_visible(False)
fig.savefig(figdir/'Patent_validation.pdf',facecolor='white')
buf=io.BytesIO();fig.savefig(buf,dpi=600,facecolor='white',format='png');buf.seek(0)
im=Image.open(buf).convert('RGB');im.save(figdir/'Patent_validation.tiff',compression='tiff_lzw',dpi=(600,600))
im.thumbnail((1100,960));im.save(figdir/'preview.png')


