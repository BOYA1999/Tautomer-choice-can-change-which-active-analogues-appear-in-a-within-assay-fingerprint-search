"""Render two experimental kinase fragments in a common coordinate frame.
Run with python -B render.py. No artificial shift or mirroring is applied.
"""
from pathlib import Path
import argparse,sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from PIL import Image
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'structures'))
import compare as c
import biotite.structure as S

def unit(x):
 return x/np.maximum(1e-10,np.linalg.norm(x,axis=-1,keepdims=True))

def make_cartoon(atoms):
 ca=atoms[atoms.atom_name=='CA']; xyz=ca.coord.astype(float)
 oxygen=atoms.coord[atoms.atom_name=='O'].astype(float)
 c_atom=atoms.coord[atoms.atom_name=='C'].astype(float)
 sse=S.annotate_sse(atoms)
 breaks=(np.diff(ca.res_id)!=1)|(np.linalg.norm(np.diff(xyz,axis=0),axis=-1)>4.3)
 for inds in np.split(np.arange(len(ca)),np.nonzero(breaks)[0]+1):
  if len(inds)<3:continue
  n=len(inds); ss=sse[inds]
  ca_xyz=xyz[inds].copy()
  # Keep loops thin. Regularize the beta and helix centerlines.
  w=np.where(ss=='b',.88,np.where(ss=='a',.85,0.))[:,None]
  smooth=gaussian_filter1d(ca_xyz,.68,axis=0,mode='nearest')
  centers=ca_xyz+w*(smooth-ca_xyz)
  direction=unit(oxygen[inds]-c_atom[inds])
  helical=ss=='a'; sheet=ss=='b'
  # Approximate the helix axis by a moving average over one turn.
  axes=unit(np.gradient(gaussian_filter1d(ca_xyz,1.75,axis=0,mode='nearest'),axis=0))
  direction[helical]=axes[helical]
  for j in range(1,n):
   if direction[j]@direction[j-1]<0:direction[j]*=-1
  direction=unit(gaussian_filter1d(direction,.86,axis=0,mode='nearest'))
  t=np.linspace(0,n-1,1+8*(n-1))
  spine=CubicSpline(np.arange(n),centers)
  center=spine(t)
  tangent=unit(spine(t,1))
  guide=CubicSpline(np.arange(n),direction)(t)
  side=unit(np.cross(tangent,guide))
  broad=unit(np.cross(side,tangent))
  width=np.where(helical,1.03,np.where(sheet,.93,.235))
  height=np.where(helical|sheet,.14,.235)
  wide=np.interp(t,np.arange(n),width)
  thin=np.interp(t,np.arange(n),height)
  for end in np.flatnonzero(sheet & ~np.r_[sheet[1:],False]):
   mask=(t>end-1.6)&(t<=end+.4)
   wide[mask]=np.interp(t[mask]-end,[-1.6,-1.45,.4],[.93,1.55,.17])
  wide=gaussian_filter1d(wide,.8)
  taper=np.clip(np.minimum(t+.03,n-1-t+.03)*4,.01,1)
  wide*=taper;thin*=taper
  angles=np.linspace(0,np.pi*2,14,endpoint=False)
  ring=center[:,None,:]+broad[:,None,:]*(wide[:,None,None]*np.cos(angles)[None,:,None])+side[:,None,:]*(thin[:,None,None]*np.sin(angles)[None,:,None])
  normals=unit(np.cross(np.roll(ring,-1,1)-np.roll(ring,1,1),np.gradient(ring,axis=0)))
  ring=np.concatenate([ring,normals],axis=-1)
  a=ring[:-1];b=ring[1:];d=np.roll(a,-1,1);e=np.roll(b,-1,1)
  yield np.concatenate([np.stack([a,b,e],axis=2),np.stack([a,e,d],axis=2)],axis=0).reshape(-1,3,6)

def render(meshes,rotation,size):
 tri=np.concatenate(meshes)
 ids=np.repeat(np.arange(2),[len(x) for x in meshes])
 tri[:,:,:3]=tri[:,:,:3]@rotation
 tri[:,:,3:]=tri[:,:,3:]@rotation
 coords=tri[:,:,:3]
 lo=coords.min((0,1));hi=coords.max((0,1))
 scale=size*.95/max((hi-lo)[:2])
 coords[:,:,:2]=(coords[:,:,:2]-lo[:2])*scale+size*.025
 W,H=np.ceil((hi[:2]-lo[:2])*scale+size*.05).astype(int)
 print(W,H,scale,flush=True)
 z=np.full(H*W,-np.inf,dtype='float32')
 normals=np.zeros((H*W,3),dtype='float32')
 group=np.zeros(H*W,dtype=np.int8)
 minimum=np.ceil(coords[:,:,:2].min(axis=1)).astype(int)
 maximum=np.floor(coords[:,:,:2].max(axis=1)).astype(int)
 dims=np.maximum(0,maximum-minimum+1); cnt=dims.prod(1)
 for start in range(0,len(tri),1000):
  idx=np.arange(start,min(start+1000,len(tri)))
  n=cnt[idx]
  if n.sum()==0:continue
  face=np.repeat(idx,n); k=np.arange(len(face))-np.repeat(n.cumsum()-n,n)
  px=minimum[face,0]+k%dims[face,0];py=minimum[face,1]+k//dims[face,0]
  ax,ay=coords[idx,0,:2].T
  ux,uy=(coords[idx,1,:2]-coords[idx,0,:2]).T
  vx,vy=(coords[idx,2,:2]-coords[idx,0,:2]).T
  den=ux*vy-uy*vx
  den[np.abs(den)<1e-12]=np.nan
  local=face-start; dx=px-ax[local];dy=py-ay[local]
  alpha=(dx*vy[local]-dy*vx[local])/den[local]
  beta=(dy*ux[local]-dx*uy[local])/den[local]
  valid=(alpha>=0)&(beta>=0)&(alpha+beta<=1)
  if not valid.any():continue
  indexes=(py*W+px)[valid];f=face[valid]
  a=alpha[valid,None];b=beta[valid,None]
  data=(tri[f,0,2:]*(1-a-b)+tri[f,1,2:]*a+tri[f,2,2:]*b).astype('float32')
  dep=data[:,0]
  np.maximum.at(z,indexes,dep)
  keep=dep>=z[indexes]
  normals[indexes[keep]]=data[keep,1:]
  group[indexes[keep]]=ids[f[keep]]
 mask=z>-np.inf
 ix=np.flatnonzero(mask)
 zz=z[ix]
 nne=unit(normals[mask])
 nne[nne[:,2]<0]*=-1
 light=unit(np.array([-.4,-.55,1.]))
 half=unit(light+[0.,0.,1.])
 base=np.array([[25,87,119],[192,106,51]],dtype=np.float32)[group[mask]]
 diffuse=np.clip(nne@light,0,1)
 spec=np.maximum(nne@half,0)**24
 shade=.62+.52*diffuse
 # Screen-space ambient occlusion using nearby depth samples.
 ao=np.zeros_like(zz)
 for radius in [.7,1.7,3.6]:
  for phi in np.linspace(0,2*np.pi,10,endpoint=False):
   dy,dx=np.rint(scale*radius*np.array([np.sin(phi),np.cos(phi)])).astype(int)
   sep=z[np.clip(ix+dy*W+dx,0,H*W-1)]-zz
   ao+=np.where((sep>.2)&(sep<11),np.clip((sep-.2)/radius,0,1)*np.clip(1-sep/13,0,1),0)
 depth=(zz-zz.min())/(zz.max()-zz.min())
 factor=(.82+.22*depth)*(1.-.9*ao/30)
 rgb=base*(shade*factor)[:,None]+(spec*36+15*(1-depth))[:,None]
 image=np.full((W*H,3),255,dtype=np.uint8)
 image[mask]=np.clip(rgb,0,255).astype(np.uint8)
 return Image.fromarray(image.reshape(H,W,3))

def main():
 cli=argparse.ArgumentParser()
 cli.add_argument('--size',type=int,default=2400)
 cli.add_argument('--angles',type=float,nargs=3,default=[-6,-44,-8])
 cli.add_argument('--output',type=str,default='FGFR2_SYK')
 args=cli.parse_args()
 c.init(c.base)
 fixed=c.get('P21802_1');mobile=c.get('P43405_1')
 fit,transformation,ix,jx=S.superimpose_structural_homologs(fixed,mobile,structural_alphabet='3di',reference_length='longer',max_iterations=30)
 length=max(S.get_residue_count(fixed),S.get_residue_count(mobile))
 score=S.tm_score(fixed,fit,ix,jx,reference_length=length)
 assert len(ix)==len(jx)>0 and np.isfinite(score) and 0<=score<=1
 x=fixed.coord[fixed.atom_name=='CA']
 eig,axes=np.linalg.eigh(np.cov(x.T))
 rotation=axes[:,[1,2,0]]
 # Orient N lobe toward the top of the panel.
 if np.mean(x[:70]@rotation[:,1])>np.mean(x[-100:]@rotation[:,1]):rotation[:,1]*=-1
 if np.linalg.det(rotation)>0:rotation[:,2]*=-1 # displayed y increases downward
 meshes=[np.concatenate(list(make_cartoon(m))) for m in (fixed,fit)]
 mat=rotation@Rotation.from_euler('xyz',args.angles,degrees=True).as_matrix().T
 img=render(meshes,mat,int(args.size*1.5))
 img=img.resize(tuple(round(d/1.5) for d in img.size),Image.Resampling.LANCZOS)
 img.save(root/(args.output+'.png'),dpi=(600,600))
 if args.size>=1500:img.save(root/(args.output+'.tiff'),dpi=(600,600),compression='tiff_lzw')
 print(img.size)
if __name__=='__main__':main()

