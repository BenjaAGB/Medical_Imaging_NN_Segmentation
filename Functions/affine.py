"""Exploratory affine and sampling interventions, separate from frozen A/B."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from Functions.augmentation import RandomAxialRotation
from Training.indexed_data import CTDataset


def generator(seed, epoch, key):
    digest=hashlib.sha256(f'extension-v1|{seed}|{epoch}|{key}'.encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8],'little')%(2**63-1))


@torch.no_grad()
def affine_joint(image,target,theta,fill):
    """One output-to-input grid for every CT window/neighbor and binary target."""
    grid=F.affine_grid(theta.to(image.device),image.shape,align_corners=False)
    fill=torch.as_tensor(fill,device=image.device).view(1,-1,1,1)
    x=F.grid_sample(image.float()-fill,grid,mode='bilinear',align_corners=False)+fill
    y=F.grid_sample(target.float(),grid,mode='nearest',align_corners=False)
    support=F.grid_sample(torch.ones_like(image[:,:1]),grid,mode='bilinear',align_corners=False)
    return x,y,support>=1-1e-6


class SmallAffine:
    """Translation OR isotropic scale; no composition, reflection, or val transform."""
    def __init__(self,c):
        self.c=c;self.kind=c['augmentation'];self.fill=RandomAxialRotation(c|{'augmentation':'none'}).fill
        if self.kind not in ['translation','scale']:raise ValueError(self.kind)
        self.probability=c.get('augmentation_probability',.5)
        if not 0<=self.probability<=1:raise ValueError('Invalid probability')

    @torch.no_grad()
    def __call__(self,x,y,v,patients,indices,epoch):
        xx=x.clone();yy=y.clone();fov=torch.ones_like(x[:,:1],dtype=torch.bool);records=[]
        for i,(patient,index) in enumerate(zip(patients,indices)):
            g=generator(self.c['seed'],epoch,f'{patient}|{int(index)}|{self.kind}')
            proposed=torch.rand((),generator=g).item()<self.probability;applied=False;retries=0;dx=dy=0.;scale=1.
            if proposed:
                for attempt in range(self.c.get('augmentation_max_retries',8)):
                    theta=torch.eye(2,3)[None]
                    if self.kind=='translation':
                        dx,dy=((torch.rand(2,generator=g)*2-1)*self.c.get('translation_fraction',.02)).tolist()
                        theta[0,0,2]=-2*dx;theta[0,1,2]=-2*dy
                    else:
                        scale=.95+.1*torch.rand((),generator=g).item();theta[0,0,0]=theta[0,1,1]=1/scale
                    a,b,f=affine_joint(x[i:i+1],y[i:i+1],theta,self.fill)
                    old=y[i].bool().flatten(1).any(1);survives=(b[0].bool()&f[0]).flatten(1).any(1)
                    if not (old&~survives).any():xx[i]=a[0];yy[i]=b[0];fov[i]=f[0];applied=True;break
                    retries+=1
            records.append({'patient':str(patient),'index':int(index),'epoch':int(epoch),'proposed':proposed,'applied':applied,'angle_degrees':0.,'retries':retries,'fallback_identity':proposed and not applied,'lost_roi_indices':[],'excluded_pixels':int((~fov[i]).sum())})
            if self.c.get('transform_trace'):
                with Path(self.c['transform_trace']).open('a') as stream:stream.write(json.dumps(records[-1]|{'kind':self.kind,'dx_fraction':dx if applied else 0,'dy_fraction':dy if applied else 0,'scale':scale if applied else 1})+'\n')
        return xx,yy,v,fov,records


class SamplingIntervention:
    """Separate no-augmentation sampling pilot, with actual source-plane trace.

    stratified: uniform ROI, then uniform annotated patient, then positive plane.
    extra_negative: retain every original positive central in the same order;
    append four fully verified negative planes per optimizer step. This changes
    physical batch size explicitly, preserving positive exposure and step count.
    """
    def __init__(self,c,root,trace):
        if c.get('mode')!='2d':raise ValueError('Sampling interventions support real 2D planes only; no synthetic 2.5D context')
        if c.get('augmentation','none')!='none':raise ValueError('Sampling and affine augmentation must remain separate experiments')
        self.c=c;self.kind=c['sampling_intervention'];self.trace=Path(trace)
        self.ds=CTDataset(root,'train','2d',preprocessing=c);self.pool=defaultdict(lambda:defaultdict(list));self.negatives=defaultdict(list)
        metadata={p:json.loads((Path(root)/'patients'/p/'metadata.json').read_text()) for p in self.ds.splits['train']}
        for i,r in enumerate(self.ds.rows):
            z=int(r['central_index']);m=metadata[r['patient']]
            for k,state in enumerate(m['slice_channel_states'][z]):
                if state=='positive' and m['slice_loss_valid'][z][k]:self.pool[k][r['patient']].append(i)
        existing={(r['patient'],int(r['central_index'])) for r in self.ds.rows}
        for patient,m in metadata.items():
            for z,(states,valid) in enumerate(zip(m['slice_channel_states'],m['slice_loss_valid'])):
                if (patient,z) in existing or not all(valid) or not all(s=='negative_verified' for s in states):continue
                self.negatives[patient].append(len(self.ds.rows))
                self.ds.rows.append({'patient':patient,'split':'train','ct_path':f'patients/{patient}/ct.npy','masks_path':f'patients/{patient}/masks.npy','metadata_path':f'patients/{patient}/metadata.json','central_index':str(z),'neighbor_indices':json.dumps([z]),'loss_valid':json.dumps(valid),'left_offset_mm':'','right_offset_mm':''})
        if self.kind not in ['stratified','extra_negative'] or len(self.pool)!=6 or not self.negatives:raise ValueError('Invalid sampling pools')

    @staticmethod
    def choose(values,g):
        return values[int(torch.randint(len(values),(1,),generator=g))]

    @torch.no_grad()
    def __call__(self,x,y,v,patients,indices,epoch):
        g=generator(self.c['seed'],epoch,json.dumps(list(zip(patients,map(int,indices)))))
        selected=[];records=[]
        for _ in range(len(x) if self.kind=='stratified' else 4):
            if self.kind=='stratified':
                roi=self.choose(list(range(6)),g);patient=self.choose(sorted(self.pool[roi]),g);i=self.choose(self.pool[roi][patient],g)
            else:
                roi=None;patient=self.choose(sorted(self.negatives),g);i=self.choose(self.negatives[patient],g)
            s=self.ds[i]
            if self.kind=='extra_negative':assert s['valid'].all() and not s['target'].any()
            else:assert s['valid'][roi] and s['target'][roi].any()
            selected.append(s);records.append({'epoch':int(epoch),'patient':s['patient'],'index':s['index'],'chosen_roi':roi,'intervention':self.kind,'all_six_verified_negative':bool(s['valid'].all() and not s['target'].any())})
        a=torch.stack([s['image'] for s in selected]).to(x.device);b=torch.stack([s['target'] for s in selected]).to(y.device);c=torch.stack([s['valid'] for s in selected]).to(v.device)
        if self.kind=='extra_negative':a=torch.cat([x,a]);b=torch.cat([y,b]);c=torch.cat([v,c])
        with self.trace.open('a') as stream:
            stream.write(json.dumps({'epoch':int(epoch),'original_positive_centrals':len(x),'effective_batch':len(a),'actual_selected':records,'original_patient_indices':list(zip(patients,map(int,indices))) if self.kind=='extra_negative' else []})+'\n')
        return a,b,c,None,[]


def make_transform(c,root,output):
    if c.get('sampling_intervention'):return SamplingIntervention(c,root,Path(output)/'sampling_actual.jsonl')
    if c['augmentation'] in ['translation','scale']:return SmallAffine(c|{'transform_trace':str(Path(output)/'affine_actual.jsonl')})
    return RandomAxialRotation(c)
