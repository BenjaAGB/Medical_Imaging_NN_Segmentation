"""Owned volumetric U-Net5: five XY reductions, native depth retained.

3x3x3 convolutions add through-plane context without inventing voxel labels.
Five XY max-pool reductions match the planar control; per-plane pool/resize
uses deterministic 2D CUDA kernels. This is our extension, not PlainConvUNet.
"""
import torch
from torch import nn
from torch.nn import functional as F

def xy_resize(x,size):
    b,c,d,h,w=x.shape
    if d!=size[0]:raise ValueError('XY-only resize cannot interpolate depth')
    out=F.interpolate(x.permute(0,2,1,3,4).reshape(b*d,c,h,w),size=size[1:],mode='bilinear',align_corners=False)
    return out.reshape(b,d,c,*size[1:]).permute(0,2,1,3,4)

def xy_pool(x):
    b,c,d,h,w=x.shape;y=F.max_pool2d(x.permute(0,2,1,3,4).reshape(b*d,c,h,w),2)
    return y.reshape(b,d,c,h//2,w//2).permute(0,2,1,3,4)

class Block3D(nn.Sequential):
    def __init__(self,a,b):
        layers=[];groups=next(g for g in [8,4,2,1] if b%g==0)
        for incoming in [a,b]:layers.extend([nn.Conv3d(incoming,b,3,padding=1,bias=False),nn.GroupNorm(groups,b),nn.ReLU(inplace=True)])
        super().__init__(*layers)

class OwnUNet5_3D(nn.Module):
    def __init__(self,base=16,cap=256):
        super().__init__();self.dim=3;self.channels=[min(base*2**i,cap) for i in range(6)];cs=self.channels
        self.stem=Block3D(2,cs[0]);self.down=nn.ModuleList([Block3D(a,b) for a,b in zip(cs[:-1],cs[1:])]);self.decode=nn.ModuleList([Block3D(cs[i+1]+cs[i],cs[i]) for i in reversed(range(5))]);self.head=nn.Conv3d(cs[0],6,1)
    def forward(self,x,return_shapes=False):
        if x.ndim!=5 or x.shape[1]!=2 or any(s%32 for s in x.shape[-2:]):raise ValueError('Expected B,2,D,H,W; H/W divisible32')
        x=self.stem(x);skips=[x];shapes={'encoder_0':list(x.shape)}
        for i,block in enumerate(self.down):
            x=block(xy_pool(x));shapes[f'down_{i+1}']=list(x.shape)
            if i<4:skips.append(x)
        for i,(block,skip) in enumerate(zip(self.decode,reversed(skips))):x=block(torch.cat([skip,xy_resize(x,skip.shape[2:])],1));shapes[f'up_{i+1}']=list(x.shape)
        x=self.head(x);shapes['logits']=list(x.shape)
        return (x,shapes) if return_shapes else x
