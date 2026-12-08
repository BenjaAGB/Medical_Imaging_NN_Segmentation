"""Seven actual reductions and expansions with capped channels and native-grid logits."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Sequential):
    def __init__(self,cin,cout,norm='group',activation='relu'):
        layers=[]
        for incoming in [cin,cout]:
            layers.append(nn.Conv2d(incoming,cout,3,padding=1,bias=False))
            if norm=='group':layers.append(nn.GroupNorm(next(g for g in [8,4,2,1] if cout%g==0),cout))
            elif norm=='batch':layers.append(nn.BatchNorm2d(cout))
            elif norm!='none':raise ValueError('Unknown norm')
            if activation not in ['relu','silu']:raise ValueError('Unknown activation')
            layers.append(nn.ReLU(inplace=True) if activation=='relu' else nn.SiLU(inplace=True))
        super().__init__(*layers)


class UNet(nn.Module):
    def __init__(self,in_channels=1,out_channels=6,base_channels=16,max_channels=256,norm='group',activation='relu',upsampling='bilinear',num_downsamples=7):
        super().__init__();self.depth=int(num_downsamples)
        if not 1<=self.depth<=7:raise ValueError('Depth must be between 1 and 7')
        self.channels=[min(base_channels*2**i,max_channels) for i in range(self.depth+1)]
        if upsampling not in ['bilinear','transpose']:raise ValueError('Unknown upsampling')
        self.upsampling=upsampling;cs=self.channels
        self.stem=Block(in_channels,cs[0],norm,activation)
        self.down=nn.ModuleList([nn.Sequential(nn.MaxPool2d(2),Block(cs[i],cs[i+1],norm,activation)) for i in range(self.depth)])
        self.up=nn.ModuleList([nn.ConvTranspose2d(cs[i+1],cs[i+1],2,stride=2) if upsampling=='transpose' else nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False) for i in reversed(range(self.depth))])
        self.decode=nn.ModuleList([Block(cs[i+1]+cs[i],cs[i],norm,activation) for i in reversed(range(self.depth))])
        self.head=nn.Conv2d(cs[0],out_channels,1)

    def forward(self,x,return_shapes=False):
        h,w=x.shape[-2:]
        factor=2**self.depth
        if min(h,w)<factor or h%factor or w%factor:raise ValueError(f'H/W must be divisible by {factor} and >= {factor}')
        shapes={};x=self.stem(x);skips=[x];shapes['encoder_0']=list(x.shape)
        for i,block in enumerate(self.down):
            x=block(x);shapes[f'down_{i+1}']=list(x.shape)
            if i<self.depth-1:skips.append(x)
        for i,(up,block,skip) in enumerate(zip(self.up,self.decode,reversed(skips))):
            x=up(x)
            if x.shape[-2:]!=skip.shape[-2:]:raise RuntimeError('Skip geometry mismatch')
            x=block(torch.cat([skip,x],dim=1));shapes[f'up_{i+1}']=list(x.shape)
        logits=self.head(x);shapes['logits']=list(logits.shape)
        return (logits,shapes) if return_shapes else logits
