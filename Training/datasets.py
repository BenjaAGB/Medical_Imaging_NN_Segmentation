"""Adapters retain paired CT centers and reuse verified native volumetric patches."""
import json
from pathlib import Path
import numpy as np
import torch
from Training.paired_data import PairedDataset,PairedMixedSampler
from Functions.augmentation import RandomAxialRotation
from Functions.affine import affine_joint,generator
from Functions.normalization import transform_hu

class PlanarTransform:
    def __init__(self,c,root,out):
        self.c=c;self.out=Path(out);self.sampler=PairedMixedSampler(c,root,out) if c['sampler']!='natural' else None
        if c['augmentation']=='rotation':
            for p in json.loads((Path(root)/'splits.json').read_text())['train']:
                spacing=json.loads((Path(root)/'patients'/p/'metadata.json').read_text())['geometry']['pixel_spacing_mm']
                if not np.isclose(spacing[0],spacing[1],atol=1e-5):raise ValueError('Axial rotation adapter currently requires square XY pixels')
        self.fill=transform_hu(np.full((1 if c['mode']=='2d' else 3,1,1),-1000,np.float32),c)[:,0,0]
        self.rotation=RandomAxialRotation(c|{'augmentation_probability':c['augmentation_probability']}) if c['augmentation'] in ['none','rotation'] else None
    @torch.no_grad()
    def __call__(self,x,y,v,patients,indices,epoch):
        if self.sampler:
            if self.c['sampler']=='mixed':x,y,v,_,_=self.sampler(x,y,v,patients,indices,epoch)
            else:
                source=self.sampler.source;g=generator(self.c['seed'],epoch,'stratified|'+json.dumps(list(zip(patients,map(int,indices)))));selected=[];draws=[]
                for _ in range(len(x)):
                    k=source.choose(list(range(6)),g);p=source.choose(sorted(source.pool[k]),g);s=source.ds[source.choose(source.pool[k][p],g)];assert s['valid'][k] and s['target'][k].any();selected.append(s);draws.append(dict(patient=p,index=s['index'],roi=k))
                x,y,v=[torch.stack([s[key] for s in selected]).to(x.device) for key in ['image','target','valid']]
                with (self.out/'sampling_actual.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=epoch,stratified=draws))+'\n')
        if self.rotation:return self.rotation(x,y,v,patients,indices,epoch)
        xx,yy=x.clone(),y.clone();support=torch.ones_like(x[:,:1],dtype=torch.bool);records=[]
        for i,(patient,index) in enumerate(zip(patients,indices)):
            g=generator(self.c['seed'],epoch,f'{patient}|{index}|{i}|{self.c["augmentation"]}')
            theta=torch.eye(2,3)[None];applied=False;parameters={}
            if torch.rand((),generator=g)<self.c['augmentation_probability']:
                if self.c['augmentation']=='translation':
                    delta=(torch.rand(2,generator=g)*2-1)*self.c['translation_fraction'];theta[0,:,2]=-2*delta;parameters['translation_fraction']=delta.tolist()
                else:
                    scale=float(self.c['scale_min']+torch.rand((),generator=g)*(self.c['scale_max']-self.c['scale_min']));theta[0,0,0]=theta[0,1,1]=1/scale;parameters['scale']=scale
                a,b,f=affine_joint(x[i:i+1],y[i:i+1],theta,self.fill);old=y[i].bool().flatten(1).any(1)&v[i];new=(b[0].bool()&f[0]).flatten(1).any(1)
                if not (old&~new).any():xx[i]=a[0];yy[i]=b[0];support[i]=f[0];applied=True
            records.append(dict(slot=i,input_patient_key=patient,index=int(index),applied=applied,parameters=parameters,excluded_pixels=int((~support[i]).sum())))
        return xx,yy,v,support,records

class VolumePatches:
    """Instance-local dataset root: no mutation of historical modules' global paths."""
    def __init__(self,c,root,split):
        from Training.native_volume import NativePatches
        root=Path(root);splits=json.loads((root/'splits.json').read_text());eligible=[];self.excluded=[]
        for p in splits[split]:
            g=json.loads((root/'patients'/p/'metadata.json').read_text())['geometry'];d=np.diff(g['positions_mm'])
            if len(g['positions_mm'])<c['patch_voxels'][0] or len(d)==0 or np.ptp(d)>.05 or not all(g['valid_context_edges']):self.excluded.append(p)
            else:eligible.append(p)
            if c['augmentation']=='rotation' and not np.isclose(*g['pixel_spacing_mm'],atol=1e-5):raise ValueError('3D axial rotation requires square XY pixels')
        if not eligible:raise ValueError('No geometrically eligible native3D patients')
        class RootedNative(NativePatches):
            def load(self,p):
                if p not in self.cache:
                    base=root/'patients'/p;self.cache[p]=(np.load(base/'ct.npy',mmap_mode='r'),np.load(base/'masks.npy',mmap_mode='r'),json.loads((base/'metadata.json').read_text()))
                return self.cache[p]
            def patch(self,p,z,cy,cx):
                ct,gt,m=self.load(p);depth,h,w=self.c['patch_voxels'];start=max(0,min(len(ct)-depth,z-depth//2));ys=max(0,min(ct.shape[1]-h,cy-h//2));xs=max(0,min(ct.shape[2]-w,cx-w//2));ns=list(range(start,start+depth))
                n=len(c['windows']) if c['preprocess'] in ['multi_window','own_ct_multiwindow'] else 1
                x=transform_hu(np.array(ct[ns,ys:ys+h,xs:xs+w]),c).reshape(depth,n,h,w).transpose(1,0,2,3).copy();y=np.array(gt[:,ns,ys:ys+h,xs:xs+w],np.float32);v=np.broadcast_to(np.asarray(m['slice_loss_valid'],bool)[ns].T[:,:,None,None],y.shape).copy()
                return torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(v)
        self.source=RootedNative(c|{'cohort':{'train':eligible},'method':'original'});self.patients=eligible;self.c=c
    def batch(self,rng,step):
        result=[];trace=[]
        for i in range(self.c['batch_size']):
            slot=step*self.c['batch_size']+i
            if self.c['sampler']=='mixed':patch,r=self.source.sample(rng,slot)
            else:
                if self.c['sampler']=='stratified':
                    k=int(rng.integers(6));ps=sorted(self.source.pool[k]);p=ps[int(rng.integers(len(ps)))];zs=self.source.pool[k][p];z=zs[int(rng.integers(len(zs)))];_,gt,_=self.source.load(p);pts=np.argwhere(gt[k,z]);cy,cx=pts[int(rng.integers(len(pts)))];role='foreground'
                else:
                    p,z=self.source.natural[int(rng.integers(len(self.source.natural)))];ct,_,_=self.source.load(p);cy=int(rng.integers(ct.shape[1]));cx=int(rng.integers(ct.shape[2]));role='natural'
                patch=self.source.patch(p,z,int(cy),int(cx));r=dict(patient=p,index=z,role=role,cy=int(cy),cx=int(cx))
            result.append(patch);trace.append(r)
        return [torch.stack([s[k] for s in result]) for k in range(3)],trace

def augment_volume(x,y,v,c,epoch,step):
    """One axial transform, identical on every native plane; no Z resampling/flips."""
    if c['augmentation']=='none':return x,y,v,[]
    xx,yy,vv=x.clone(),y.clone(),v.clone();records=[]
    fill=transform_hu(np.full((1,1,1),-1000,np.float32),c)[:,0,0]
    for i in range(len(x)):
        # Reuse the planar transform with independent channels and per-voxel validity warp.
        d=x.shape[2];z=x[i].permute(1,0,2,3);target=y[i].permute(1,0,2,3);valid=v[i].permute(1,0,2,3)
        g=generator(c['seed'],epoch,f'volume|{step}|{i}');theta=torch.eye(2,3)[None];applied=False
        if torch.rand((),generator=g)<c['augmentation_probability']:
            if c['augmentation']=='rotation':
                angle=float((torch.rand((),generator=g)*2-1)*c['rotation_degrees'])*torch.pi/180;a=torch.cos(torch.tensor(angle));b=torch.sin(torch.tensor(angle));theta[0,:2,:2]=torch.tensor([[a,-b],[b,a]])
            elif c['augmentation']=='translation':theta[0,:,2]=-2*(torch.rand(2,generator=g)*2-1)*c['translation_fraction']
            else:
                scale=float(c['scale_min']+torch.rand((),generator=g)*(c['scale_max']-c['scale_min']));theta[0,0,0]=theta[0,1,1]=1/scale
            a,b,f=affine_joint(z,target,theta.expand(d,-1,-1),fill);_,valid_warp,_=affine_joint(z,valid.float(),theta.expand(d,-1,-1),fill);valid_warp=valid_warp.bool()&f
            old=(target.bool()&valid).any((0,2,3));new=(b.bool()&valid_warp).any((0,2,3))
            if not (old&~new).any():xx[i]=a.permute(1,0,2,3);yy[i]=b.permute(1,0,2,3);vv[i]=valid_warp.permute(1,0,2,3);applied=True
        records.append(dict(epoch=epoch,step=step,slot=i,applied=applied,theta=theta.tolist()))
    return xx,yy,vv,records
