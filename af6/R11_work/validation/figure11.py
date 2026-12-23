from pathlib import Path
import numpy as np,pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
B=Path(__file__).resolve().parent
p=pd.read_csv(B/'same_target.csv').set_index('test_accession')
s=pd.read_csv(B/'transfer_summary.csv').query("test=='novel' and scope=='available' and outcome=='active_pct'").set_index('match')
d=pd.read_csv(B/'resampling.csv').query("outcome=='change'")
c='#212A32';blue='#105A86';red='#BD481D';light='#A3AFB7';gray='#52636C'
mpl.rcParams.update({'font.family':'Arial','font.size':8.6,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.7,'axes.edgecolor':c,'xtick.color':c,'ytick.color':c,'xtick.major.size':2.6,'ytick.major.size':0,'text.color':c,'axes.labelcolor':c,'pdf.fonttype':42})
f=plt.figure(figsize=(7.20,5.90))
def label(x,y,t,s):f.text(x,y,t,fontsize=12,weight='bold');f.text(x+.036,y,s,fontsize=9.45,weight='bold')
changed=p[p.reference_changes.gt(0)|p.test_changes.gt(0)].sort_values(['test_active_pct','reference_active_pct'],ascending=[False,True])
genes=pd.read_csv(B.parent/'features/accessions.csv',keep_default_na=False).set_index('accession').gene
aliases={'HTR2C':'5-HT2C','PADI4':'PAD4'}
target={}
for accession,row in changed.iterrows():
 gene=genes.loc[accession] or accession
 target[accession]=accession+'*' if accession=='Q01538' else aliases.get(gene,gene)
sample_sizes=d.loc[d['mode'].eq('all'),'panels'].unique()
all_label=f'All {int(sample_sizes[0])}' if len(sample_sizes)==1 else 'All'
label(.008,.961,'a',f'Active neighbours changed in one or both patents for {len(changed)} of {len(p)} targets')
A=f.add_axes([.175,.527,.49,.353]);A.set_xlim(-.6,66);A.set_xticks([0,10,20,30,40,50,60]);A.set_ylim(len(target)-.35,-.6)

A.set_yticks(range(len(target)),list(target.values()));A.set_xlabel('Queries with a different active set (%)',labelpad=3)
A.tick_params(axis='y',pad=10)
A.grid(axis='x',c='#DFE4E7',lw=.4)
for i,k in enumerate(target):
 r=p.loc[k];a,b=r.reference_active_pct,r.test_active_pct
 A.plot([a,b],[i,i],lw=1.05,c=light,clip_on=False)
 for x,m,col,t,pre in [(a,'o',blue,1.275,'reference_'),(b,'s',red,1.615,'test_')]:
  A.plot(x,i,marker=m,color=col,ms=4.65,mec='white',mew=.45,clip_on=False)
  A.text(t,i,f"{r[pre+'changes']:.0f} / {r[pre+'eligible']:.0f}",transform=A.get_yaxis_transform(),ha='right',va='center',color=col,fontsize=8.25)
A.text(1.275,1.056,'Original',transform=A.transAxes,ha='right',weight='bold',color=blue)
A.text(1.615,1.056,'Held out',transform=A.transAxes,ha='right',weight='bold',color=red)
def legend(ax,ls,xy,size=8.1):
 h=[Line2D([0],[0],marker=m,linestyle='none',color=col,ms=4.8,label=v) for v,m,col in ls]
 ax.legend(handles=h,loc='lower left',bbox_to_anchor=xy,ncol=len(ls),frameon=False,fontsize=size,borderaxespad=0,handletextpad=.18,columnspacing=.8,handlelength=1)
legend(A,[('Original patent','o',blue),('Held-out patent','s',red)],(-.023,1.025))
label(.008,.393,'b','Estimates from related proteins')
label(.548,.393,'c','Testing a sample of 20 compounds')
L=f.add_axes([.178,.092,.316,.239]);R=f.add_axes([.681,.092,.30,.239])
keys=['Pfam','GO','name','class','seq','3D'];names=['Pfam','GO function','Name','Class','Sequence','3D']
for i,k in enumerate(keys):
 r=s.loc[k]
 L.plot([0,r.flat_mae],[i,i],color='#D9DEE1',lw=.7)
 for col,v,m in [(c,r.mae,'o'),(light,r.flat_mae,'s'),(red,r.zero_mae,'|')]:
  L.plot(v,i,m,color=col,ms=7 if m=='|' else 4.4,mew=1.3 if m=='|' else .5,mec=red if m=='|' else 'white')
L.set_yticks(range(6),[f'{name}  ({int(s.loc[k,"n"])})' for k,name in zip(keys,names)],fontsize=8.1);L.set_xlim(-.2,11);L.set_ylim(5.55,-.6)
L.set_xticks([0,2,4,6,8,10]);L.set_xlabel('Mean absolute error (pp)',labelpad=3)
legend(L,[('Matched','o',c),('Mean','s',light),('Zero','|',red)],(-.18,1.015),7.8)
R.axvline(.5,lw=.7,ls='--',c=light)
for i,k in enumerate(['all','Pfam','GO','name','class']):
 x=d[d['mode']==k]
 for field,col,mark,dy in [('chemical_auc',blue,'o',-.084),('target_auc',red,'s',.084)]:
  if x[field].notna().sum()==0:continue
  l,m,u=x[field].quantile([.025,.5,.975])
  R.plot([l,u],[i+dy,i+dy],lw=1.08,c=col)
  R.plot(m,i+dy,mark,ms=4.6,c=col)
R.set_ylim(4.51,-.57);R.set_yticks(range(5),[all_label,'Pfam','GO function','Name','Class'],fontsize=8.1)
R.set_xlim(.365,.86);R.set_xticks([.4,.5,.6,.7,.8]);R.set_xlabel('AUROC for any change',labelpad=3)
legend(R,[('Local sample','o',blue),('Protein','s',red)],(-.07,1.015),7.8)
f.savefig(B/'Figure_11.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'},facecolor='white')
from PIL import Image
with Image.open(B/'Figure_11.tiff') as raw:
 assert raw.mode in ('RGB','RGBA')
 if raw.mode=='RGBA':assert raw.getchannel('A').getextrema()==(255,255)
 rgb=raw.convert('RGB')
rgb.save(B/'Figure_11.tiff',compression='tiff_lzw',dpi=(600,600))
f.savefig(B/'Figure_11.pdf',facecolor='white')
f.savefig(B/'preview.png',dpi=144,facecolor='white')

