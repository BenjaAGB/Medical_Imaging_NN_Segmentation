"""Native CT inference adapter, preserving frozen batch/AMP/context behavior."""
import contextlib,json,os
from pathlib import Path
import numpy as np
import torch
from Functions.config import create_model
from Functions.reproducibility import seed_all
from Functions.normalization import transform_hu
from Functions.common import ROIS,sha,write
from Inference.dicom_reader import read_ct,context

def autocast(c):
    if str(c['device']).startswith('cuda') and c.get('amp',True):
        dtype={'bf16':torch.bfloat16,'fp16':torch.float16}.get(c.get('precision'),torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        return torch.amp.autocast('cuda',dtype=dtype)
    return contextlib.nullcontext()

def load_model(c,checkpoint):
    seed_all(c['seed']);m=create_model(c).to(c['device']);state=torch.load(checkpoint,map_location=c['device'],weights_only=True);m.load_state_dict(state,strict=True);m.eval()
    if any(not torch.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite checkpoint')
    return m

def predict_arrays(model,c,hu,g):
    """GT-free probabilities in exact original voxel coordinates."""
    shape=(6,*hu.shape);prob=np.full(shape,np.nan,np.float32)
    if c['mode']=='3d':
        dif=np.diff(g['positions_mm'])
        if len(dif)==0 or np.ptp(dif)>.05 or not all(g['valid_context_edges']):raise ValueError('3D inference requires a regular compatible native lattice')
        if hu.shape[1]%32 or hu.shape[2]%32:raise ValueError('Native3D XY must be divisible32; no unverified padding/resampling')
        channels=len(c['windows']) if c['preprocess'] in ['multi_window','own_ct_multiwindow'] else 1
        x=transform_hu(hu,c).reshape(len(hu),channels,*hu.shape[1:]).transpose(1,0,2,3).copy()
        from Inference.sliding_window import sliding_window
        with torch.inference_mode(),autocast(c):p,coverage=sliding_window(model,torch.from_numpy(x)[None].to(c['device']),tuple(c['patch_voxels']))
        assert coverage.all();prob[:]=p[0].float().cpu().numpy()
        if not np.isfinite(prob).all():raise FloatingPointError('Nonfinite3D probabilities')
        status=['inferred_native_3D']*len(hu);neighbors={}
    else:
        if c['mode']=='2d':strict={z:[z] for z in range(len(hu))};edges={};status=['inferred_native_2D']*len(hu)
        else:strict,edges,status=context(g,c['max_neighbor_distance_mm'],c['edge_policy'])
        neighbors=strict|edges
        # Keep original strict batching EXACT. Experimental edges are a separate batch.
        with torch.inference_mode():
            for group in [strict,edges]:
                keys=sorted(group)
                for i in range(0,len(keys),c['inference_batch_size']):
                    zz=keys[i:i+c['inference_batch_size']];x=np.stack([transform_hu(hu[group[z]],c) for z in zz])
                    with autocast(c):p=model(torch.from_numpy(x).to(c['device'])).float().sigmoid().cpu().numpy()
                    if not np.isfinite(p).all():raise FloatingPointError('Nonfinite inference probabilities')
                    for j,z in enumerate(zz):prob[:,z]=p[j]
    return prob,status,neighbors

def infer(c,checkpoint,output,dicom_dir=None,dataset_root=None,patient=None,series_uid=None):
    out=Path(output)
    if out.exists():raise FileExistsError('Inference output already exists')
    if c['edge_policy']!='strict':
        from Functions.common import ROOT
        evidence=ROOT/'checkpoints/baseline/edge_policy_validation.json'
        if not evidence.exists():raise ValueError('Missing experimental edge evidence')
        e=json.loads(evidence.read_text())
        if not e.get('technical_gate_passed') or e['checkpoint_sha256']!=sha(checkpoint):raise ValueError('Experimental edge evidence differs from checkpoint')
        if c['mode']!='2_5d' or c['preprocess']!='multi_window' or c['threshold']!=.5 or c['max_neighbor_distance_mm']!=5:raise ValueError('Experimental policy only tested for the frozen baseline protocol')
    hu,ct,g,private=read_ct(dicom_dir=dicom_dir,dataset_root=dataset_root,patient=patient,series_uid=series_uid)
    out.mkdir(parents=True,mode=0o700);write(out/'effective_config.json',c)
    model=load_model(c,checkpoint);p,status,ns=predict_arrays(model,c,hu,g);mask=np.nan_to_num(p,nan=-1)>=np.asarray(c['threshold'],np.float32).reshape((-1,1,1,1)) if isinstance(c['threshold'],list) else np.nan_to_num(p,nan=-1)>=c['threshold']
    np.save(out/'probabilities.npy',p);np.save(out/'predicted_masks.npy',mask.astype(np.uint8));np.save(out/'coverage.npy',np.array([s.startswith('inferred') for s in status]))
    write(out/'geometry.json',g);write(out/'source_ct_private.json',private)
    info=dict(ROIs=ROIS,checkpoint_sha256=sha(checkpoint),checkpoint=str(Path(checkpoint).resolve()),mode=c['mode'],normalization=c['preprocess'],threshold=c['threshold'],edge_policy=c['edge_policy'],plane_status=status,inferred_indices=[z for z,s in enumerate(status) if s.startswith('inferred')],not_inferred_indices=[z for z,s in enumerate(status) if not s.startswith('inferred')],neighbor_indices={str(k):v for k,v in ns.items()},offsets_mm={str(k):(np.array(g['positions_mm'])[v]-g['positions_mm'][k]).tolist() for k,v in ns.items()},expert_masks_loaded=False,loss_valid_read=False,RTSTRUCT_read_for_prediction=False,clinical_validation=False,config=c)
    write(out/'inference.json',info)
    for f in out.iterdir():f.chmod(0o600)
    return dict(planes=len(ct),inferred=len(info['inferred_indices']),not_inferred=len(info['not_inferred_indices']),experimental=c['edge_policy']!='strict',output=str(out.resolve()))
