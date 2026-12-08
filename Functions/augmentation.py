"""Joint deterministic axial augmentation; never changes data on disk.

One output-to-input affine grid per sample is reused for every CT window /
neighbor and all central ROI masks. Positive angle is counterclockwise in
array-view coordinates. CT is bilinear; labels are nearest-neighbor. FOV
excludes any CT interpolation footprint touching padding. No flips.
"""
import hashlib,math
import torch
from torch.nn import functional as F
from Functions.normalization import transform_hu
import numpy as np


def rotation_grid(angles,height,width,device):
    theta=torch.zeros(len(angles),2,3,device=device,dtype=torch.float32)
    rad=torch.as_tensor(angles,device=device,dtype=torch.float32)*math.pi/180
    theta[:,0,0]=rad.cos();theta[:,1,1]=rad.cos()
    theta[:,0,1]=-rad.sin()*height/width;theta[:,1,0]=rad.sin()*width/height
    return F.affine_grid(theta,(len(angles),1,height,width),align_corners=False)


@torch.no_grad()
def rotate_joint(image,target,angles,fill=None):
    if image.ndim!=4 or target.ndim!=4 or image.shape[0]!=target.shape[0] or image.shape[-2:]!=target.shape[-2:]:raise ValueError('Joint rotation geometry mismatch')
    if len(angles)!=len(image):raise ValueError('Need one angle per sample')
    h,w=image.shape[-2:];grid=rotation_grid(angles,h,w,image.device)
    if fill is None:fill=torch.full((image.shape[1],),-1.,device=image.device)
    fill=torch.as_tensor(fill,device=image.device,dtype=torch.float32).view(1,-1,1,1)
    if fill.shape[1] not in [1,image.shape[1]]:raise ValueError('Fill channel mismatch')
    x=F.grid_sample(image.float()-fill,grid,mode='bilinear',padding_mode='zeros',align_corners=False)+fill
    y=F.grid_sample(target.float(),grid,mode='nearest',padding_mode='zeros',align_corners=False)
    coverage=F.grid_sample(torch.ones((len(image),1,h,w),device=image.device),grid,mode='bilinear',padding_mode='zeros',align_corners=False)
    fov=coverage>=1-1e-6
    # Exact identity is important for the A/B controls and for rejected transforms.
    for i,angle in enumerate(angles):
        if float(angle)==0:x[i]=image[i];y[i]=target[i];fov[i]=True
    return x,y,fov


class RandomAxialRotation:
    """Sample-keyed randomness independent of loader workers and model/shuffle RNG."""
    def __init__(self,config):
        self.config=dict(config);self.kind=config.get('augmentation','none');self.degrees=float(config.get('rotation_degrees',6.));self.probability=float(config.get('augmentation_probability',.5));self.retries=int(config.get('augmentation_max_retries',8));self.seed=int(config['seed'])
        if self.kind not in ['none','rotation'] or not 0<=self.probability<=1 or not 0<=self.degrees<180 or self.retries<1:raise ValueError('Invalid augmentation configuration')
        slices=1 if config['mode']=='2d' else 3
        self.fill=transform_hu(np.full((slices,1,1),-1000.,np.float32),config)[:,0,0].tolist()

    def proposal(self,patient,index,epoch):
        key=f'axial-rotation-v1|{self.seed}|{int(epoch)}|{patient}|{int(index)}'.encode()
        generator=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8],'little')%(2**63-1))
        apply=self.kind=='rotation' and torch.rand((),generator=generator).item()<self.probability
        angles=[(torch.rand((),generator=generator).item()*2-1)*self.degrees for _ in range(self.retries)] if apply else [0.]
        return apply,angles

    @torch.no_grad()
    def __call__(self,image,target,valid,patients,indices,epoch):
        records=[]
        if self.kind=='none':return image,target,valid,None,records
        proposals=[self.proposal(p,z,epoch) for p,z in zip(patients,indices)]
        angles=[a[0] for _,a in proposals];x,y,fov=rotate_joint(image,target,angles,self.fill)
        original_positive=target.bool().flatten(2).any(2)
        for i,(p,z) in enumerate(zip(patients,indices)):
            tries=0;lost=[];fallback=False
            if proposals[i][0]:
                while True:
                    survived=(y[i].bool()&fov[i]).flatten(1).any(1)
                    lost=torch.nonzero(original_positive[i]&~survived).flatten().cpu().tolist()
                    if not lost:break
                    tries+=1
                    if tries>=len(proposals[i][1]):
                        fallback=True;angles[i]=0.;x[i]=image[i];y[i]=target[i];fov[i]=True;break
                    angles[i]=proposals[i][1][tries];xx,yy,ff=rotate_joint(image[i:i+1],target[i:i+1],[angles[i]],self.fill);x[i]=xx[0];y[i]=yy[0];fov[i]=ff[0]
            records.append({'patient':str(p),'index':int(z),'epoch':int(epoch),'proposed':bool(proposals[i][0]),'applied':bool(angles[i]!=0),'angle_degrees':float(angles[i]),'retries':tries,'fallback_identity':fallback,'lost_roi_indices':lost,'excluded_pixels':int((~fov[i]).sum())})
        return x,y,valid,fov,records
