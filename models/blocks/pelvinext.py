"""PelviNeXt research network: ConvNeXt scales, local context and gated skips.

Independent implementation; not a MedNeXt alias. Six independent native-grid logits.
2.5D shared stem plus learned three-plane fusion, or concatenated input ablation.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ChannelNorm(nn.Module):
    """LayerNorm over channels at every spatial position (small-batch safe)."""
    def __init__(self,channels):
        super().__init__();self.norm=nn.LayerNorm(channels,eps=1e-6)
    def forward(self,x):
        return self.norm(x.movedim(1,-1)).movedim(-1,1)


class ConvNeXtBlock(nn.Module):
    def __init__(self,channels,dim=2,kernel=7,expansion=4):
        super().__init__();conv=nn.Conv2d if dim==2 else nn.Conv3d
        k=kernel if dim==2 else (1,kernel,kernel)
        self.dw=conv(channels,channels,k,padding=kernel//2 if dim==2 else (0,kernel//2,kernel//2),groups=channels)
        self.depth=nn.Identity() if dim==2 else conv(channels,channels,(3,1,1),padding=(1,0,0),groups=channels)
        self.norm=ChannelNorm(channels);self.expand=conv(channels,channels*expansion,1);self.project=conv(channels*expansion,channels,1)
        self.gamma=nn.Parameter(torch.ones(channels)*1e-3)
    def forward(self,x):
        y=self.project(F.gelu(self.expand(self.norm(self.depth(self.dw(x))))))
        return x+y*self.gamma.view(1,-1,*([1]*(x.ndim-2)))


class LocalContext(nn.Module):
    """Independent windows at bottleneck; bounded tokens, no full-image attention."""
    def __init__(self,channels,heads=4,window=4):
        super().__init__();self.window=window;self.norm=nn.LayerNorm(channels);self.attn=nn.MultiheadAttention(channels,heads,batch_first=True)
    def forward(self,x):
        # 3D uses per-plane local XY attention; inter-plane context is separable convolution.
        if x.ndim==5:
            b,c,d,h,w=x.shape;y=self.forward(x.permute(0,2,1,3,4).reshape(b*d,c,h,w));return y.reshape(b,d,c,h,w).permute(0,2,1,3,4)
        b,c,h,w=x.shape;s=self.window;ph=(-h)%s;pw=(-w)%s
        y=F.pad(x,(0,pw,0,ph));hh,ww=y.shape[-2:]
        tokens=y.reshape(b,c,hh//s,s,ww//s,s).permute(0,2,4,3,5,1).reshape(-1,s*s,c)
        # Padded tokens cannot enter queries of valid locations as keys/values.
        mask=torch.ones((b,1,h,w),device=x.device);mask=F.pad(mask,(0,pw,0,ph))
        mask=mask.reshape(b,1,hh//s,s,ww//s,s).permute(0,2,4,3,5,1).reshape(-1,s*s)==0
        t=self.norm(tokens);y=tokens+self.attn(t,t,t,key_padding_mask=mask,need_weights=False)[0]
        return y.reshape(b,hh//s,ww//s,s,s,c).permute(0,5,1,3,2,4).reshape(b,c,hh,ww)[...,:h,:w]


class SkipGate(nn.Module):
    def __init__(self,channels,dim):
        super().__init__();conv=nn.Conv2d if dim==2 else nn.Conv3d
        self.skip=conv(channels,max(4,channels//2),1);self.context=conv(channels,max(4,channels//2),1);self.score=conv(max(4,channels//2),1,1)
    def forward(self,s,x):return s*torch.sigmoid(self.score(F.gelu(self.skip(s)+self.context(x))))


class PelviNeXt(nn.Module):
    def __init__(self,in_channels=2,base_channels=16,max_channels=256,depth=4,blocks=2,kernel=7,expansion=4,skip_attention=False,bottleneck_attention=False,mode='2d',context_fusion='shared',heads=4,window=4):
        super().__init__()
        if mode not in ['2d','2_5d','3d']:raise ValueError('Unknown mode')
        if depth<1 or depth>5 or kernel%2!=1 or blocks<1:raise ValueError('Invalid block geometry')
        self.mode=mode;self.depth=depth;self.dim=3 if mode=='3d' else 2;conv=nn.Conv3d if self.dim==3 else nn.Conv2d
        self.shared=mode=='2_5d' and context_fusion=='shared'
        if self.shared and in_channels!=6:raise ValueError('Shared2.5D requires slice-major 3x2 HU windows')
        self.channels=[min(base_channels*2**i,max_channels) for i in range(depth+1)]
        self.stem=conv(2 if self.shared else in_channels,self.channels[0],3,padding=1)
        self.context_fuse=nn.Conv2d(self.channels[0]*3,self.channels[0],1) if self.shared else nn.Identity()
        self.encode=nn.ModuleList([nn.Sequential(*[ConvNeXtBlock(c,self.dim,kernel,expansion) for _ in range(blocks)]) for c in self.channels])
        stride=2 if self.dim==2 else (1,2,2)
        self.down=nn.ModuleList([nn.Sequential(ChannelNorm(a),conv(a,b,2 if self.dim==2 else (1,2,2),stride=stride)) for a,b in zip(self.channels[:-1],self.channels[1:])])
        self.context=LocalContext(self.channels[-1],heads,window) if bottleneck_attention else nn.Identity()
        self.proj=nn.ModuleList([conv(self.channels[i+1],self.channels[i],1) for i in reversed(range(depth))])
        self.gates=nn.ModuleList([SkipGate(self.channels[i],self.dim) if skip_attention else nn.Identity() for i in reversed(range(depth))])
        self.fuse=nn.ModuleList([nn.Sequential(conv(self.channels[i]*2,self.channels[i],1),*[ConvNeXtBlock(self.channels[i],self.dim,kernel,expansion) for _ in range(blocks)]) for i in reversed(range(depth))])
        self.head=conv(self.channels[0],6,1);self.has_gates=skip_attention
    def forward(self,x,return_shapes=False):
        if x.ndim!=self.dim+2 or min(x.shape[-2:])<2**self.depth:raise ValueError('Input rank/size incompatible')
        if self.shared:
            b,_,h,w=x.shape;x=self.context_fuse(self.stem(x.reshape(b*3,2,h,w)).reshape(b,-1,h,w))
        else:x=self.stem(x)
        skips=[];shapes={}
        for i,block in enumerate(self.encode):
            x=block(x);shapes[f'encoder_{i}']=list(x.shape)
            if i<self.depth:skips.append(x);x=self.down[i](x)
        x=self.context(x)
        for i,(projection,gate,fuse,skip) in enumerate(zip(self.proj,self.gates,self.fuse,reversed(skips))):
            if self.dim==3 and getattr(self,'deterministic_xy_upsampling',False):
                from models.unet3d import xy_resize
                x=projection(xy_resize(x,skip.shape[2:]))
            else:x=projection(F.interpolate(x,size=skip.shape[2:],mode='bilinear' if self.dim==2 else 'trilinear',align_corners=False))
            s=gate(skip,x) if self.has_gates else skip;x=fuse(torch.cat([s,x],1));shapes[f'decoder_{i}']=list(x.shape)
        x=self.head(x);shapes['logits']=list(x.shape)
        return (x,shapes) if return_shapes else x
