"""Plot every changed patent shortlist together with the corresponding subset summaries."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from PIL import Image
B=Path(__file__).resolve().parent;R=B.parent
F=R/'transfer'
a=pd.read_csv(R/'edge/lists.csv.gz').query('series=="patent" and unique_first==1 and (gain==1 or loss==1)').copy()
a['before']=a.nM/a.old_best
a['after']=a.nM/a.new_best
a=a.sort_values(['gain','after','before','assay','query','side'],ascending=False)
assert not a.empty and (a.gain+a.loss).eq(1).all()
n_gain,n_loss=int(a.gain.sum()),int(a.loss.sum())
assert n_gain+n_loss==len(a)
assert (a[['before','after']]>0).all().all()
s=pd.read_csv(F/'scores.csv').query("selection=='primary' and series=='patent'")
m=pd.read_csv(R/'chem/markers.csv').query("scope=='informative' and outcome=='switch' and marker=='n5'").set_index('series')
e=pd.read_csv(F/'evaluation.csv').query('selection=="primary" and series=="patent" and model=="combined"').set_index('split')
p=pd.read_csv(F/'policy_subsets.csv').query('series=="patent" and method=="adaptive" and reference=="base"').set_index('subset')
ink='#192F3C'; gray='#56646A'; light='#B5BFC1';blue='#096980';red='#B44820'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':7.7,'axes.labelsize':8,'axes.edgecolor':gray,'axes.labelcolor':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.55,'text.color':ink,'xtick.color':gray,'ytick.color':ink,'xtick.major.size':2.5,'xtick.major.width':.5,'pdf.fonttype':42})
fig=plt.figure(figsize=(7.15,5.96))
def title(x,y,k,label):
 fig.text(x,y,k,fontsize=11.7,weight='bold',va='baseline')
 fig.text(x+.035,y,label,fontsize=9.2,weight='bold',va='baseline')
title(.008,.963,'a','How the 8 + 2 rule changes retrieval')
ax=fig.add_axes([.083,.094,.395,.807])
ax.set_xscale('log')
lo,hi=.73,244  # log-axis presentation range used for this panel
ax.set_xlim(lo,hi)
top=len(a)+2.3
ax.set_ylim(-.1,top+1.2)
ax.set_yticks([])
ticks=[j*10.**k for k in range(int(np.floor(np.log10(lo))),int(np.ceil(np.log10(hi)))+1)
       for j in (1,2,5) if lo<=j*10.**k<=hi]
ax.set_xticks(ticks,labels=[f'{t:g}' for t in ticks])
ax.xaxis.set_minor_locator(NullLocator())
ax.axvline(10,color=ink,ls=(0,(3,2.5)),lw=.8)
ax.set_xlabel('Best recorded improvement over query (fold)',labelpad=5.5)
levels=top-np.arange(len(a))-1.55*a.loss.to_numpy()
if n_gain and n_loss:
 ax.axhline(top-n_gain-.75,color=light,lw=.5)
for i,row in enumerate(a.itertuples()):
 y=levels[i]
 c=blue if row.gain else red
 ax.plot([row.before,row.after],[y,y],lw=1.02,c=c,alpha=.8,zorder=1)
 ax.plot(row.before,y,'o',ms=3.55,mew=.9,mec=c,mfc='white',zorder=2)
 ax.plot(row.after,y,'o',ms=3.85,mew=.3,mec=c,mfc=c,zorder=3)
for subset,count,label,color in [(a.gain,n_gain,'rescued lists',blue),(a.loss,n_loss,'new misses',red)]:
 if count:
  mid=.753 if color==blue else .256
  ax.text(-.124,mid,f'{count} {label}',transform=ax.transAxes,rotation=90,
          ha='center',va='center',color=color,weight='bold',fontsize=8.6)
for loc,label,fc in [(.032,'Starting list','white'),(.459,'After 8 + 2',ink)]:
 ax.plot(loc,1.036,'o',mfc=fc,mec=ink,ms=4.3,transform=ax.transAxes,clip_on=False)
 ax.text(loc+.032,1.036,label,va='center',transform=ax.transAxes)
def right(y,h,limits,labels,ys):
 a=fig.add_axes([.685,y,.284,h])
 a.set_xlim(*limits);a.set_yticks(ys,labels);a.tick_params(axis='y',length=0,pad=5)
 return a
title(.503,.963,'b','Five-membered rings containing N')
bx=right(.715,.176,(-.6,26),['Initial','Replication','Patents','Restricted'],[3,2,1,0])
bx.set_ylim(-.55,3.56)
for j,g in enumerate(['initial','additional','patent','restricted']):
 if j<3:
  r=m.loc[g];v=100*r.positive_events/r.positive_n;w=100*r.negative_events/r.negative_n
 else:
  t=s[s.remaining];v=100*t[t.n5==1].switch.mean();w=100*t[t.n5==0].switch.mean()
 bx.plot([v,w],[3-j]*2,'-',lw=1.25,c=light)
 bx.plot(w,3-j,'o',mfc='white',mec=ink,mew=.88,ms=4.55);bx.plot(v,3-j,'o',mfc=ink,mec=ink,ms=4.5)
bx.set_xticks([0,5,10,15,20,25]);bx.set_xlabel('Queries with a switch (%)',labelpad=2)
for loc,label,fc in [(.02,'Present',ink),(.52,'Absent','white')]:
 bx.plot(loc,1.175,'o',mfc=fc,mec=ink,ms=4.1,transform=bx.transAxes,clip_on=False)
 bx.text(loc+.047,1.175,label,va='center',transform=bx.transAxes)
title(.503,.586,'c','Switch prediction on unseen scaffolds')
names=['New scaffold','Strict','Restricted']
subs=['novel','strict','novel_remaining']
cx=right(.394,.153,(.265,.85),names,[2,1,0])
cx.axvline(.5,lw=.7,c=gray,ls=(0,(3,2)))
cx.set_ylim(-.48,2.5)
for i,k in enumerate(subs):
 r=e.loc[k]
 cx.plot([r.auc_lo,r.auc_hi],[2-i]*2,lw=1.25,c=ink,solid_capstyle='butt')
 cx.plot(r.auc,2-i,'D',ms=4.3,c=ink)
cx.set_xticks([.3,.4,.5,.6,.7,.8]);cx.set_xlabel('AUROC of the combined score',labelpad=2)
title(.503,.272,'d','Adaptive review with ten places')
peak=p.loc[subs,['gains','losses']].to_numpy().max()
step=max(1,int(np.ceil(peak/10))*5)
extent=37
dx=right(.094,.142,(-extent,extent),names,[2,1,0]);dx.set_ylim(-.5,2.5)
dx.axvline(0,lw=.6,c=gray)
for i,k in enumerate(subs):
 r=p.loc[k]
 for x,col,direction in [(-r.losses,red,-1),(r.gains,blue,1)]:
  dx.barh(2-i,x,height=.48,color=col)
  dx.text(x+direction*1.7,2-i,str(abs(int(x))),va='center',ha='left' if direction>0 else 'right',c=col,weight='bold')
ticks=np.arange(-2,3)*step
dx.set_xticks(ticks,labels=[str(abs(x)) for x in ticks])
dx.set_xlabel('New misses           Rescued lists',labelpad=4)
fig.savefig(B/'Figure_12.pdf')
fig.savefig(B/'Figure_12.png',dpi=300)
fig.savefig(B/'Figure_12.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
with Image.open(B/'Figure_12.tiff') as img:
 rgb=img.convert('RGB')
rgb.save(B/'Figure_12.tiff',dpi=(600,600),compression='tiff_lzw')
fig.savefig(B/'figure_preview.png',dpi=157)
plt.close(fig)
