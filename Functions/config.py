"""Configuration precedence and strict compatibility, preserving frozen presets."""
import copy,json,hashlib
from pathlib import Path
import yaml
from Functions.common import ROOT,DATA,ROIS,sha,portable_path

ALIASES={'unet5':'unet5_control','pelvinext_a':'pelvinext_conv_only','pelvinext_c':'pelvinext_bottleneck_attention'}
NORMALIZATIONS=['multi_window','current_soft_window','wide_hu_window','nnunet_ct_style','own_ct_multiwindow']
DEFAULT=dict(model='unet5_control',mode='2_5d',preprocess='multi_window',windows=[[-160,240],[-500,1500]],augmentation='none',rotation_degrees=3.,augmentation_probability=.5,translation_fraction=.02,scale_min=.95,scale_max=1.05,loss='bce_dice',bce_weight=.5,dice_weight=.5,sampler='mixed',epochs=100,batch_size=8,lr=.0003,weight_decay=.01,seed=43,data_seed=43,num_workers=0,amp=True,precision='auto',patience=15,grad_clip=1.,base_channels=16,max_channels=256,num_downsamples=5,pelvi_depth=4,blocks=2,kernel=3,expansion=4,context_fusion='shared',deterministic_xy_upsampling=True,threshold=.5,max_neighbor_distance_mm=5.,edge_policy='strict',inference_batch_size=4,patch_voxels=[8,128,128],optimizer='adamw',scheduler='none',selection_metric='joint_v1',dataset_root=str(DATA),window_center=40,window_width=400,wide_window=[-1000,1500],steps_per_epoch=None,validation_batches=None,limit_samples=None,min_free_disk_gb=3.,device='cpu')
RENAMES={'model':'model','normalization':'preprocess','sampling':'sampler','rotation_probability':'augmentation_probability','early_stopping_patience':'patience','max_steps_per_epoch':'steps_per_epoch'}
ALLOWED=set(DEFAULT)|{'pos_weight','ct_statistics','window_ct_statistics','source_config','preset','own_deep_supervision','training_method','norm','activation','upsampling','scheduler_t_max','min_lr','momentum','validation_protocol','cohort','method','negative_fraction','init_weights','dataset_fingerprint','dataset_version','ROIs','selection','normalization','encoder','pretrained','encoder_seed','encoder_window_size','input_size','dropout','mini_sample_policy','decoder_channels','decoder_blocks','decoder_dim','decoder_depths','num_heads','window_size','mlp_ratio','mini_indices','augmentation_max_retries','audit_gradients','min_free_disk_gb','data_seed','context_fusion','limit','device','normalization','base_lr'}

def read(path):
    d=yaml.safe_load(Path(path).read_text())
    if not isinstance(d,dict):raise ValueError('Configuration must be a YAML/JSON mapping')
    return d

def canonical(d):
    d=dict(d)
    for old,new in RENAMES.items():
        if old!=new and old in d:d[new]=d.pop(old)
    if 'model' in d:d['model']=ALIASES.get(d['model'],d['model'])
    return d

def baseline():
    lock=read(ROOT/'checkpoints/baseline/baseline.lock.yaml')
    candidate=ROOT/'checkpoints/baseline/best.pth'
    if not candidate.exists():raise FileNotFoundError('Install authorized baseline at checkpoints/baseline/best.pth')
    if sha(candidate)!=lock['checkpoint_sha256']:raise ValueError('Baseline checksum mismatch')
    return read(ROOT/'checkpoints/baseline/model_config.json'),candidate,lock

def resolve(args):
    c=copy.deepcopy(DEFAULT);checkpoint=getattr(args,'checkpoint',None);preset=getattr(args,'preset',None)
    if preset:
        p,default_checkpoint,_=baseline();c.update(p);checkpoint=checkpoint or (default_checkpoint if args.routine!='train' else None)
    if getattr(args,'resume',None):
        import torch
        saved=torch.load(args.resume,map_location='cpu',weights_only=False)
        if saved.get('cli_training_schema')!=2:raise ValueError('Historical training state is read-only; use a new run and --init-weights')
        c.update(saved['config'])
    # A checkpoint owns architecture, normalization and modality. Load before explicit overrides.
    if checkpoint:
        config_path=getattr(args,'model_config',None) or Path(checkpoint).parent/'model_config.json'
        if not Path(config_path).exists():raise ValueError('Checkpoint requires adjacent model_config.json or --model-config')
        c.update(read(config_path))
    if getattr(args,'config',None):
        user=canonical(read(args.config));unknown=set(user)-ALLOWED
        if unknown:raise ValueError('Unknown configuration keys: '+', '.join(sorted(unknown)))
        c.update(user)
        if 'seed' in user and 'data_seed' not in user:c['data_seed']=user['seed']
    for k,v in vars(args).items():
        key=RENAMES.get(k,k)
        if v is not None and key in DEFAULT:c[key]=v
    c['model']=ALIASES.get(c['model'],c['model'])
    if c['windows'] and not isinstance(c['windows'][0],(list,tuple)):c['windows']=[c['windows'][:2],c['windows'][2:]]
    if isinstance(c.get('dataset_root'),Path):c['dataset_root']=str(c['dataset_root'].resolve())
    if getattr(args,'stats_json',None):
        key='window_ct_statistics' if c['preprocess']=='own_ct_multiwindow' else 'ct_statistics'
        c[key]=read(args.stats_json)
    if c.get('model')=='unet5_3d_own':c['model']='unet5_control';c['mode']='3d'
    if 'seed' in vars(args) and args.seed is not None:c['data_seed']=args.seed
    if getattr(args,'precision',None) is not None:c['amp']=args.precision!='fp32'
    # Historical AMP false remains false unless explicitly overridden.
    if not c.get('amp',True):c['precision']='fp32'
    elif c.get('precision')=='fp32':c['amp']=False
    if checkpoint:validate_checkpoint(c,Path(checkpoint),getattr(args,'model_config',None))
    validate(c)
    if args.routine=='train' and (c.get('own_deep_supervision') or c['optimizer']!='adamw' or c['scheduler']!='none'):raise ValueError('New CLI training supports AdamW/no scheduler/no deep supervision; legacy protocols remain in their runners')
    if args.routine=='train' and c['mode']=='3d' and c['num_workers']!=0:raise ValueError('The native3D patch sampler is synchronous; set --num-workers 0')
    c['dataset_root']=portable_path(c['dataset_root'])
    return c,Path(checkpoint).resolve() if checkpoint else None

def validate(c):
    if c['model'] not in ALIASES.values():raise ValueError('Only unet5, pelvinext_a, pelvinext_c are supported for training')
    if c['model']=='unet5_control' and (c['num_downsamples']!=5 or c.get('norm','group')!='group' or c.get('activation','relu')!='relu' or c.get('upsampling','bilinear')!='bilinear'):raise ValueError('unet5 has fixed five reductions, GroupNorm/ReLU and bilinear upsampling; incompatible inactive parameters are not accepted')
    if c['model'].startswith('pelvi') and (not 1<=c['pelvi_depth']<=5 or c['blocks']<1 or c['kernel']<1 or c['kernel']%2!=1 or c['expansion']<1 or c['context_fusion'] not in ['shared','concat']):raise ValueError('Invalid active PelviNeXt block/fusion settings')
    if c['mode'] not in ['2d','2_5d','3d']:raise ValueError('Unknown modality')
    if c['preprocess'] not in NORMALIZATIONS:raise ValueError('Unknown HU normalization')
    if c.get('ROIs',ROIS)!=ROIS:raise ValueError('Checkpoint ROI order differs from six-channel contract')
    if c['batch_size']<1 or c['epochs']<1 or c['lr']<=0 or c['weight_decay']<0:raise ValueError('Positive batch/epochs/lr and nonnegative weight decay required')
    if c['base_channels']<1 or c['max_channels']<c['base_channels'] or c['patience']<0:raise ValueError('Invalid channel bounds or stopping patience')
    for key in ['steps_per_epoch','validation_batches','limit_samples']:
        if c.get(key) is not None and c[key]<1:raise ValueError(key+' must be positive')
    if c['sampler'] not in ['natural','mixed','stratified']:raise ValueError('Unknown sampler')
    if c['sampler']=='mixed' and c['batch_size']<3:raise ValueError('mixed requires batch>=3; B8=natural4/stratified3/negative1')
    if c['augmentation'] not in ['none','rotation','translation','scale']:raise ValueError('Intensity/noise/flips are not supported by this verified interface')
    if not 0<=c['augmentation_probability']<=1 or not 0<=c['rotation_degrees']<=30:raise ValueError('Probability[0,1] and rotation[0,30] required')
    if not 0<=c['translation_fraction']<=.2 or not 0<c['scale_min']<=c['scale_max']<=2:raise ValueError('Invalid scale/translation range')
    if c['loss'] not in ['bce','bce_dice','weighted_bce_dice']:raise ValueError('Unknown loss')
    if min(c['bce_weight'],c['dice_weight'])<0 or c['bce_weight']+c['dice_weight']<=0:raise ValueError('Invalid loss weights')
    if c['precision'] not in ['auto','fp32','bf16','fp16']:raise ValueError('Unknown precision')
    if c['precision']=='fp16' and c['device']=='cpu':raise ValueError('fp16 training requires CUDA GradScaler')
    if c['precision']=='bf16' and c['device']=='cpu':raise ValueError('bf16 runtime verified on CUDA only; use fp32/auto on CPU')
    if c['edge_policy'] not in ['strict','replicate_nearest']:raise ValueError('Unsupported edge policy')
    if c['mode']!='2_5d' and c['edge_policy']!='strict':raise ValueError('Experimental edge policy is2.5D only')
    if c['max_neighbor_distance_mm']<=0:raise ValueError('Positive physical neighbor distance required')
    if c['mode']=='3d':
        d,h,w=c['patch_voxels']
        if d<2 or h!=w or h%32 or min(h,w)<32:raise ValueError('3D patch requires depth>=2, square XY divisible32')
        if c['model']=='unet5_control' and channels(c)!=2:raise ValueError('Existing U-Net5_3D has2inputchannels; use multi_window/own_ct_multiwindow')
    if c['inference_batch_size']<1 or c['num_workers']<0 or c['grad_clip']<=0:raise ValueError('Invalid inference batch/workers/gradient clip')
    import numpy as np
    threshold=np.asarray(c['threshold'])
    if threshold.shape not in [(),(6,)] or not np.isfinite(threshold).all() or np.any((threshold<=0)|(threshold>=1)):raise ValueError('Threshold must be scalar or six finite values within(0,1)')
    if c['window_width']<=0 or c['wide_window'][1]<=c['wide_window'][0]:raise ValueError('Invalid HU window range/width')
    for lo,hi in c['windows']:
        if not np.isfinite([lo,hi]).all() or hi<=lo:raise ValueError('Invalid HU window')
    for name in ['ct_statistics','window_ct_statistics']:
        if name in c and c[name].get('split')!='train':raise ValueError('CT statistics must be derived exclusively from train')
    if c['preprocess']=='nnunet_ct_style' and 'ct_statistics' not in c:raise ValueError('Provide frozen train-only ct_statistics in config')
    if c['preprocess']=='own_ct_multiwindow' and 'window_ct_statistics' not in c:raise ValueError('Provide frozen train-only window_ct_statistics')
    if c['preprocess']=='nnunet_ct_style':
        s=c['ct_statistics']
        if not all(k in s for k in ['mean','std','percentile_00_5','percentile_99_5']) or not np.isfinite([s[k] for k in ['mean','std','percentile_00_5','percentile_99_5']]).all() or s['std']<=0 or s['percentile_99_5']<=s['percentile_00_5']:raise ValueError('Invalid train CT statistics')
    if c['preprocess']=='own_ct_multiwindow':
        s=c['window_ct_statistics']
        if len(s.get('windows',[]))!=len(c['windows']) or any(x.get('std',0)<=0 or x.get('p995',0)<=x.get('p005',0) for x in s['windows']):raise ValueError('Invalid per-window train statistics')
    if c['model'].startswith('pelvi') and c['mode']=='2_5d' and c.get('context_fusion')=='shared' and channels(c)!=6:raise ValueError('Shared PelviNeXt2.5D requires two windows per plane; use context_fusion=concat for another input layout')

def channels(c):
    n=len(c['windows']) if c['preprocess'] in ['multi_window','own_ct_multiwindow'] else 1
    return n*(3 if c['mode']=='2_5d' else 1)

def thresholds(c,ndim=3):
    import numpy as np
    t=np.asarray(c['threshold'],np.float32)
    return t if t.ndim==0 else t.reshape(6,*([1]*(ndim-1)))

def create_model(c):
    from models.registry import build_model
    return build_model(c)

def validate_checkpoint(c,path,config_path=None):
    original=read(config_path or path.parent/'model_config.json')
    model='unet5_control' if original.get('model')=='unet5_3d_own' else original.get('model')
    expected=DEFAULT|original|{'model':model}
    keys=['model','mode','preprocess','base_channels','max_channels','windows','pelvi_depth','blocks','kernel','expansion','context_fusion','own_deep_supervision']
    if c['model']=='unet5_control':keys=[k for k in keys if k not in ['pelvi_depth','blocks','kernel','expansion','context_fusion']]
    keys+=['ct_statistics'] if c['preprocess']=='nnunet_ct_style' else ['window_ct_statistics'] if c['preprocess']=='own_ct_multiwindow' else []
    if c['preprocess']=='current_soft_window':keys+=['window_center','window_width']
    if c['preprocess']=='wide_hu_window':keys+=['wide_window']
    for key in keys:
        if c.get(key)!=expected.get(key):raise ValueError('Checkpoint incompatible with requested '+key)
    if original.get('ROIs')!=ROIS:raise ValueError('Checkpoint has incompatible ROI order')
