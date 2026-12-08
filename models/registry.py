from torch import nn
from .unet5 import UNet
from .unet3d import OwnUNet5_3D
from .blocks.pelvinext import PelviNeXt
from Functions.normalization import input_channels

def build_model(c):
    name=c["model"];mode=c["mode"];n=len(c["windows"]) if c["preprocess"] in ["multi_window","own_ct_multiwindow"] else 1
    if mode!="3d":n=input_channels(c)
    if name=="unet5_control":
        return OwnUNet5_3D(c["base_channels"],c["max_channels"]) if mode=="3d" else UNet(n,6,c["base_channels"],c["max_channels"],num_downsamples=5)
    if name not in ["pelvinext_conv_only","pelvinext_bottleneck_attention"]:raise ValueError("Only owned models are supported")
    m=PelviNeXt(n,c["base_channels"],c["max_channels"],c["pelvi_depth"],c["blocks"],c["kernel"],c["expansion"],False,name=="pelvinext_bottleneck_attention",mode,c["context_fusion"]);m.deterministic_xy_upsampling=True
    return m
