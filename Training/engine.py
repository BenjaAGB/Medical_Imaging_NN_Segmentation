"""Small general engine using existing models/data/sampling; exact epoch resume."""
import csv,json,random,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from Functions.config import create_model,thresholds
from Training.datasets import PairedDataset,PlanarTransform,VolumePatches,augment_volume
from Functions.precision import autocast
from Functions.losses import masked_loss
from Functions.reproducibility import seed_all,atomic_save,env_info
from Functions.common import ROIS,sha,write,csvout,add_counts
from Functions.metrics import Metrics,macro


def fingerprint(root):
    return {name:sha(Path(root)/name) for name in ['dataset_info.json','splits.json','config.json','samples_2d.csv','samples_2_5d.csv','validation.json']}

def derive_weights(root):
    positive=np.zeros(6,np.int64);negative=positive.copy()
    for p in json.loads((Path(root)/'splits.json').read_text())['train']:
        base=Path(root)/'patients'/p;gt=np.load(base/'masks.npy',mmap_mode='r');v=np.array(json.loads((base/'metadata.json').read_text())['slice_loss_valid'],bool)
        for k in range(6):
            n=int(gt[k,v[:,k]].sum());positive[k]+=n;negative[k]+=int(v[:,k].sum())*gt.shape[-1]*gt.shape[-2]-n
    return np.clip(np.sqrt(negative/np.maximum(positive,1)),1,8).tolist()

@torch.inference_mode()
def validate(net,c,root):
    net.eval();metric=Metrics();losses=[];limit=c.get('validation_batches')
    if c['mode']!='3d':
        ds=PairedDataset(root,'val',c['mode'],preprocessing=c,limit=c.get('limit_samples'));loader=DataLoader(ds,batch_size=c['batch_size'],shuffle=False,num_workers=c['num_workers'])
        for i,s in enumerate(loader):
            if limit and i>=limit:break
            x,y,v=[s[k].to(c['device']) for k in ['image','target','valid']]
            with autocast(c):z=net(x)
            losses.append(float(masked_loss(z,y,v,c)));p=z.float().sigmoid().cpu().numpy()>=thresholds(c)
            for j,patient in enumerate(s['patient']):add_counts(metric,p[j],s['target'][j].numpy(),s['valid'][j].numpy(),patient)
    else:
        source=VolumePatches(c,root,'val');count=0
        from Training.native_volume import validation_layout
        d,h,w=c['patch_voxels']
        for p in source.patients:
            ct,gt,m=source.source.load(p)
            for start,ys,xs,keep in validation_layout(ct.shape,c['patch_voxels']):
                if limit and count>=limit:break
                x,y,v=[a[None].to(c['device']) for a in source.source.patch(p,start+d//2,ys+h//2,xs+w//2)];v=v&torch.tensor(keep,device=c['device'])[None,None,:,None,None]
                with autocast(c):z=net(x)
                losses.append(float(masked_loss(z,y,v,c)));pred=z.float().sigmoid().cpu().numpy()[0]>=thresholds(c,4);target=y[0].cpu().numpy();valid=v[0].cpu().numpy()
                for dz in range(d):
                    if keep[dz]:add_counts(metric,pred[:,dz],target[:,dz],valid[:,dz].all((1,2)),p)
                count+=1
            if limit and count>=limit:break
    result=metric.result();result['loss']=float(np.mean(losses)) if losses else None;result['diagnostic_limited']=bool(limit or c.get('limit_samples'));return result

def train(c,root,out,resume=None,init_weights=None):
    out=Path(out);root=Path(root).resolve();c=dict(c)
    if resume and init_weights:raise ValueError('--resume and --init-weights are mutually exclusive')
    if not resume and out.exists():raise FileExistsError('Training output already exists')
    seed_all(c['seed']);fp=fingerprint(root);info=json.loads((root/'dataset_info.json').read_text());assert info['channels']==ROIS
    if json.loads((root/'validation.json').read_text())['status']!='passed':raise ValueError('Dataset is not verified')
    # Split validation is shared with the actual planar loader.
    splits=json.loads((root/'splits.json').read_text());ss=list(map(set,splits.values()))
    if any(ss[i]&ss[j] for i in range(len(ss)) for j in range(i)):raise ValueError('Patient split leakage')
    if c['loss']=='weighted_bce_dice':c['pos_weight']=derive_weights(root);c['pos_weight_source']='train_only_sqrt_negative_over_positive_clip1_8'
    if resume:
        s=torch.load(resume,map_location='cpu',weights_only=False)
        if s.get('cli_training_schema')!=2:raise ValueError('Historical states are read-only: use a new run with --init-weights, or an explicit legacy runner')
        ignored={'epochs','patience','device','num_workers','min_free_disk_gb'}
        if any(s['config'].get(k)!=v for k,v in c.items() if k not in ignored) or s['dataset_fingerprint']!=fp:raise ValueError('Resume config or dataset fingerprint differs')
        if c['epochs']<=s['epoch']:raise ValueError('Resume epochs must exceed saved epoch')
        if Path(resume).resolve().parent!=out.resolve():raise ValueError('Resume output must match checkpoint directory')
    else:out.mkdir(parents=True)
    write(out/'invocation.json',dict(command=__import__('sys').argv,config=c,cli_training_schema=2))
    if c.get('own_deep_supervision'):raise ValueError('New CLI training does not change historical deep-supervision protocols; disable own_deep_supervision for a new basic run')
    model=create_model(c).to(c['device']);opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    if c['optimizer']!='adamw' or c['scheduler']!='none':raise ValueError('CLI training currently verifies AdamW with no scheduler; historical other optimizers remain in legacy runners')
    if init_weights:model.load_state_dict(torch.load(init_weights,map_location=c['device'],weights_only=True),strict=True)
    gen=torch.Generator().manual_seed(c.get('data_seed',c['seed']));rng=np.random.default_rng(c['seed'])
    if c['mode']!='3d':
        ds=PairedDataset(root,'train',c['mode'],preprocessing=c,limit=c.get('limit_samples'));loader=DataLoader(ds,batch_size=c['batch_size'],shuffle=True,num_workers=c['num_workers'],generator=gen);transform=PlanarTransform(c,root,out)
    else:
        source=VolumePatches(c,root,'train');write(out/'geometry_exclusions.json',dict(excluded=source.excluded,eligible=source.patients));loader=None
    scaler=torch.amp.GradScaler('cuda',enabled=str(c['device']).startswith('cuda') and c['amp'] and (c['precision']=='fp16' or c['precision']=='auto' and not torch.cuda.is_bf16_supported()))
    history=[];start=1;best=-float('inf');bad=0;best_epoch=0;global_step=0
    if resume:
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);scaler.load_state_dict(s['scaler']);history=s['history'];start=s['epoch']+1;best=s['best'];bad=s['bad'];best_epoch=s['best_epoch'];global_step=s['global_step']
        torch.set_rng_state(s['torch_rng']);np.random.set_state(s['numpy_rng']);random.setstate(s['python_rng']);gen.set_state(s['loader_rng']);rng.bit_generator.state=s['patch_rng']
        if str(c['device']).startswith('cuda'):torch.cuda.set_rng_state(s['cuda_rng'],c['device'])
    mc=c|dict(ROIs=ROIS,dataset_root=str(root),dataset_version=info['run_id'],dataset_fingerprint=fp)
    if c['mode']=='3d' and c['model']=='unet5_control':mc['model']='unet5_3d_own'
    write(out/'config.json',c);write(out/'model_config.json',mc);write(out/'env.json',env_info(c['device']));write(out/'dataset_fingerprint.json',fp)
    for epoch in range(start,c['epochs']+1):
        if __import__('shutil').disk_usage(out).free<c['min_free_disk_gb']*1024**3:raise OSError('Insufficient disk for safe checkpoint persistence')
        model.train();losses=[];started=time.time();steps=c.get('steps_per_epoch') or (len(loader) if loader else 100);iterator=iter(loader) if loader else None
        for i in range(steps):
            if loader:
                try:samples=next(iterator)
                except StopIteration:break
                x,y,v=[samples[k].to(c['device']) for k in ['image','target','valid']];x,y,v,fov,trace=transform(x,y,v,samples['patient'],samples['index'].tolist(),epoch)
            else:
                (x,y,v),trace=source.batch(rng,i);x,y,v=[a.to(c['device']) for a in [x,y,v]];x,y,v,au=augment_volume(x,y,v,c,epoch,i);trace=dict(sampling=trace,augmentation=au);fov=None
            if not v.any():continue
            if fov is not None and not (v.bool()[...,None,None]&fov.bool()).any():continue
            with (out/'transforms.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=epoch,step=i,trace=trace))+'\n')
            opt.zero_grad(set_to_none=True)
            with autocast(c):z=model(x)
            if not torch.isfinite(z).all():raise FloatingPointError('Nonfinite logits')
            loss=masked_loss(z,y,v,c,fov);assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),c['grad_clip'],error_if_nonfinite=True);scaler.step(opt);scaler.update();losses.append(float(loss.detach()));global_step+=1
        val=validate(model,c,root)
        if val['diagnostic_limited']:score=-val['loss']
        else:
            from Functions.selection import joint_score
            score=joint_score(val) if c['mode']!='3d' else macro(val['roi'],'all_valid_dice')
        improved=score>best
        if improved:best=score;bad=0;best_epoch=epoch;write(out/'best_validation.json',val)
        else:bad+=1
        history.append(dict(epoch=epoch,global_step=global_step,train_loss=float(np.mean(losses)) if losses else None,val_loss=val['loss'],val_dice_positive=val['macro_dice'],val_dice_valid=macro(val['roi'],'all_valid_dice'),selection_score=score,seconds=time.time()-started,**{f'dice_{k}':r['dice'] for k,r in enumerate(val['roi'])},**{f'iou_{k}':r['iou'] for k,r in enumerate(val['roi'])}))
        state=dict(cli_training_schema=2,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=None,scaler=scaler.state_dict(),epoch=epoch,config=c,dataset_fingerprint=fp,history=history,best=best,bad=bad,best_epoch=best_epoch,global_step=global_step,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),loader_rng=gen.get_state(),patch_rng=rng.bit_generator.state,cuda_rng=torch.cuda.get_rng_state(c['device']) if str(c['device']).startswith('cuda') else None)
        if improved:atomic_save(model.state_dict(),out/'best.pth');atomic_save(state,out/'best.pt')
        atomic_save(model.state_dict(),out/'last.pth');atomic_save(state,out/'training_state.pth');csvout(out/'history.csv',history);print(json.dumps(history[-1]),flush=True)
        with (out/'train.log').open('a') as log:log.write(json.dumps(history[-1])+'\n')
        if c['patience'] and bad>=c['patience']:break
    from Functions.visualization import curves
    # Legacy plotter is reused with its historical ROI column names.
    curves([r|{'val_dice':r['val_dice_positive']} for r in history],out)
    write(out/'completed.json',dict(status='completed',epochs=history[-1]['epoch'],best_epoch=best_epoch,global_step=global_step,limited_diagnostic=val['diagnostic_limited'],test_accessed=False))
    return dict(output=str(out.resolve()),epochs=history[-1]['epoch'],best_epoch=best_epoch,global_step=global_step)
