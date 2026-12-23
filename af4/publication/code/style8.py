"""Shared production settings. Dimensions in millimetres, type in points."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
import fitz
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'plots'
OUT.mkdir(exist_ok=True)
AF2=ROOT/'af2'
AF4=ROOT/'af4'
BLUE='#2166AC'; RED='#BE5028'; GRAY='#72787E'; GREEN='#087F76'; PURPLE='#75589B'; BLACK='#202225'
FONT='Arial' if 'Arial' in {f.name for f in fm.fontManager.ttflist} else 'Liberation Sans' if 'Liberation Sans' in {f.name for f in fm.fontManager.ttflist} else 'DejaVu Sans'
mpl.rcParams.update({'font.family':FONT,'font.size':8,'text.color':BLACK,'axes.edgecolor':BLACK,'axes.labelcolor':BLACK,
'xtick.color':BLACK,'ytick.color':BLACK,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'mathtext.fontset':'stixsans',
'axes.linewidth':.65,'axes.titlesize':8.5,'axes.titleweight':'normal','axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.7,'ytick.major.size':2.7,'xtick.major.pad':2.5,'ytick.major.pad':2.5,
'legend.fontsize':7.5,'legend.frameon':False,'axes.unicode_minus':True,'lines.linewidth':1.1,'lines.markersize':4.2,'figure.facecolor':'white',
'figure.dpi':120,'savefig.facecolor':'white','svg.fonttype':'none','image.composite_image':False})
def figmm(height,width=178):
    return plt.figure(figsize=(width/25.4,height/25.4))
def label(fig,letter,x,y):
    return fig.text(x,y,letter,ha='left',va='top',fontsize=11,fontweight='bold',color=BLACK)
def export_pdf(path, stem=None):
    path=Path(path)
    if stem is None: stem=path.with_suffix('')
    stem=Path(stem)
    with fitz.open(path) as pdf:
        p=pdf[0]
        for dpi,ext in [(250,'.png'),(600,'.tiff')]:
            pix=p.get_pixmap(dpi=dpi,colorspace=fitz.csRGB,alpha=False)
            im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            im.save(str(stem)+ext,dpi=(dpi,dpi),**({'compression':'tiff_lzw'} if ext=='.tiff' else {}))
        pix=p.get_pixmap(dpi=145,alpha=False)
        qc=ROOT/'qc'
        qc.mkdir(exist_ok=True)
        pix.save(str(qc/(stem.name+'.png')))
def save(fig,n):
    path=OUT/(f'Figure_{n:02}.pdf' if isinstance(n,int) else str(n)+'.pdf')
    fig.savefig(path,format='pdf',dpi=600,metadata={'Creator':'Matplotlib','CreationDate':None,'ModDate':None})
    plt.close(fig)
    export_pdf(path)
    return path
