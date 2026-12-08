import json
from pathlib import Path
import numpy as np
import torch
from Functions.common import DATA
from Functions.normalization import transform_hu

class NativePatches:
    def __init__(self,c):
        self.c=c;self.cache={};self.pool={k:{} for k in range(6)};self.natural=[];self.negative=[]
        for p in c['cohort']['train']:
            _,_,meta=self.load(p);g=meta['geometry'];d=np.diff(g['positions_mm'])
            if len(d)==0 or np.ptp(d)>.05 or d.min()<=0:raise ValueError('3D requires one regular physical lattice')
            for z,(states,valid) in enumerate(zip(meta['slice_channel_states'],meta['slice_loss_valid'])):
                if any(valid):self.natural.append((p,z))
                if all(valid) and all(s=='negative_verified' for s in states):
                    depth=c['patch_voxels'][0];start=max(0,min(len(meta['slice_loss_valid'])-depth,z-depth//2));ns=range(start,start+depth)
                    if all(all(meta['slice_loss_valid'][i]) and all(s=='negative_verified' for s in meta['slice_channel_states'][i]) for i in ns):self.negative.append((p,z))
                for k,s in enumerate(states):
                    if valid[k] and s=='positive':self.pool[k].setdefault(p,[]).append(z)
        if c.get('sampler','mixed') in ['mixed','stratified'] and any(not self.pool[k] for k in range(6)):raise ValueError('Missing verified positive sampling support')
        if c.get('sampler','mixed')=='mixed' and not self.negative:raise ValueError('Missing fully verified negative patch support for mixed sampler')
    def load(self,p):
        if p not in self.cache:
            base=DATA/'patients'/p;self.cache[p]=(np.load(base/'ct.npy',mmap_mode='r'),np.load(base/'masks.npy',mmap_mode='r'),json.loads((base/'metadata.json').read_text()))
        return self.cache[p]
    def patch(self,p,z,cy,cx):
        ct,gt,m=self.load(p);depth,side,_=self.c['patch_voxels'];start=max(0,min(len(ct)-depth,z-depth//2));ys=max(0,min(ct.shape[1]-side,cy-side//2));xs=max(0,min(ct.shape[2]-side,cx-side//2));ns=list(range(start,start+depth))
        d=np.diff(np.array(m['geometry']['positions_mm'])[ns]);assert len(ns)==depth and d.min()>0 and np.ptp(d)<=.05
        if not all(m['geometry']['valid_context_edges'][start:start+depth-1]):raise ValueError('Incompatible native CT context edge in volumetric patch')
        hu=np.array(ct[ns,ys:ys+side,xs:xs+side]);x=transform_hu(hu,self.c).reshape(depth,2,side,side).transpose(1,0,2,3).copy();y=np.array(gt[:,ns,ys:ys+side,xs:xs+side],np.float32);v=np.broadcast_to(np.asarray(m['slice_loss_valid'],bool)[ns].T[:,:,None,None],y.shape).copy()
        return torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(v)
    def sample(self,rng,slot):
        # Exact8-slot original D_mixed proportions; inspired expected1/3FG,
        # both preserve negatives and valid-positive ROI-uniform selection.
        if self.c['method']=='original':role='natural' if slot%8<4 else 'foreground' if slot%8<7 else 'negative'
        else:
            u=rng.random();role='foreground' if u<1/3 else 'negative' if u<1/3+1/8 else 'natural'
        k=None
        if role=='foreground':
            k=int(rng.integers(6));ps=sorted(self.pool[k]);p=ps[int(rng.integers(len(ps)))];zs=self.pool[k][p];z=zs[int(rng.integers(len(zs)))];_,gt,_=self.load(p);points=np.argwhere(gt[k,z]);cy,cx=points[int(rng.integers(len(points)))].tolist()
        else:
            pool=self.negative if role=='negative' else self.natural;p,z=pool[int(rng.integers(len(pool)))];cy,cx=map(int,rng.integers(64,449,size=2))
        patch=self.patch(p,z,cy,cx)
        if role=='foreground' and not (patch[1][k].bool()&patch[2][k]).any():raise AssertionError('Foreground vanished')
        if role=='negative' and (not patch[2].all() or patch[1].any()):raise AssertionError('Negative volume patch must be fully verified background')
        return patch,dict(patient=p,index=z,role=role,roi=k,cy=cy,cx=cx,valid_voxels=int(patch[2].sum()))


def validation_layout(shape,patch):
    """Physical native blocks; each voxel scored exactly once, without GT crops."""
    depth,side,width=patch
    if shape[1]%side or shape[2]%width or side!=width:raise ValueError('Native XY must tile exactly; no implicit padding/resampling')
    if shape[0]<depth:raise ValueError('Volume shorter than patch')
    starts=list(range(0,shape[0]-depth+1,depth))
    if starts[-1]!=shape[0]-depth:starts.append(shape[0]-depth)
    seen=set()
    for start in starts:
        keep=[start+dz not in seen for dz in range(depth)];seen.update(range(start,start+depth))
        for ys in range(0,shape[1],side):
            for xs in range(0,shape[2],width):yield start,ys,xs,keep

