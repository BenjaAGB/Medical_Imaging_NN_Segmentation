"""Deterministic HU transforms shared by loaders and inference; no GT input.

Multi-window ordering is slice-major: inferior-soft, inferior-bone,
central-soft, central-bone, superior-soft, superior-bone.
Statistics are frozen train foreground values stored directly in the config.
"""
import numpy as np

NAMES=('current_soft_window','wide_hu_window','nnunet_ct_style','multi_window','own_ct_multiwindow')

def input_channels(config):
    return (1 if config['mode']=='2d' else 3)*(len(config.get('windows',[[-160,240],[-500,1500]])) if config.get('preprocess') in ['multi_window','own_ct_multiwindow'] else 1)

def transform_hu(hu,config):
    x=np.array(hu,dtype=np.float32,copy=True)
    if x.ndim!=3:raise ValueError('Expected slice,H,W HU array')
    name=config.get('preprocess','current_soft_window')
    if name not in NAMES:raise ValueError('Unknown preprocessing')
    if name=='own_ct_multiwindow':
        stats=config['window_ct_statistics']
        if stats['split']!='train' or len(stats['windows'])!=2:raise ValueError('Train-only two-window statistics required')
        result=[]
        for plane in x:
            for (lo,hi),s in zip(config['windows'],stats['windows']):
                if s['std']<=0:raise ValueError('Invalid CT std')
                result.append((np.clip(plane,max(lo,s['p005']),min(hi,s['p995']))-s['mean'])/s['std'])
        return np.stack(result).astype(np.float32)
    if name=='nnunet_ct_style':
        stats=config['ct_statistics']
        if stats['split']!='train' or stats['std']<=0:raise ValueError('Invalid train-only statistics')
        return ((np.clip(x,stats['percentile_00_5'],stats['percentile_99_5'])-stats['mean'])/max(stats['std'],1e-8)).astype(np.float32)
    if name=='multi_window':
        windows=config.get('windows',[[-160,240],[-500,1500]])
        output=[]
        for plane in x:
            for low,high in windows:
                if high<=low:raise ValueError('Invalid HU window')
                output.append(2*(np.clip(plane,low,high)-low)/(high-low)-1)
        return np.stack(output).astype(np.float32)
    if name=='wide_hu_window':low,high=config.get('wide_window',[-1000,1500])
    else:
        center=config.get('window_center',40);width=config.get('window_width',400)
        low,high=center-width/2,center+width/2
    if high<=low:raise ValueError('Invalid HU window')
    return (2*(np.clip(x,low,high)-low)/(high-low)-1).astype(np.float32)
