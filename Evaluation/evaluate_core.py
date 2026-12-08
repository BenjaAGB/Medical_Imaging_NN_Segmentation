"""Checkpoint evaluation with direct counts, frozen test protocol and no tuning."""
import json
from pathlib import Path
import numpy as np
import torch
from Training.engine import fingerprint
from Functions.config import thresholds
from Training.datasets import PairedDataset
from Inference.core import load_model,autocast,predict_arrays
from Functions.metrics import Metrics,macro
from Functions.common import ROIS,sha,write,csvout,add_counts

def evaluate(c,checkpoint,root,output,split='val',protocol=None):
    out=Path(output);root=Path(root)
    if out.exists():raise FileExistsError('Evaluation output exists')
    if split=='test':
        if not protocol:raise ValueError('Test requires --protocol-json frozen before evaluation')
        p=json.loads(Path(protocol).read_text())
        if p.get('checkpoint_sha256')!=sha(checkpoint) or p.get('thresholds')!=([c['threshold']]*6 if not isinstance(c['threshold'],list) else c['threshold']):raise ValueError('Frozen test checkpoint/threshold mismatch')
    original=json.loads((Path(checkpoint).parent/'model_config.json').read_text())
    actual=fingerprint(root)
    if original.get('dataset_fingerprint') and any(actual.get(k)!=v for k,v in original['dataset_fingerprint'].items()):raise ValueError('Evaluation dataset fingerprint differs')
    ds=PairedDataset(root,split,'2_5d' if c['mode']=='3d' else c['mode'],preprocessing=c,limit=c.get('limit_samples'));model=load_model(c,checkpoint);metric=Metrics();slice_rows=[];out.mkdir(parents=True);write(out/'effective_config.json',c);volumes={};examples=0
    for i in range(len(ds)):
        if c.get('validation_batches') and i>=c['validation_batches']*c['batch_size']:break
        s=ds[i];p=s['patient'];z=s['index']
        if c['mode']=='3d':
            if p not in volumes:
                ct=np.load(root/'patients'/p/'ct.npy',mmap_mode='r');g=json.loads((root/'patients'/p/'metadata.json').read_text())['geometry'];volumes={p:predict_arrays(model,c,ct,g)[0]}
            prob=volumes[p][:,z]
        else:
            with torch.inference_mode(),autocast(c):prob=model(s['image'][None].to(c['device'])).float().sigmoid()[0].cpu().numpy()
        gt=s['target'].numpy();valid=s['valid'].numpy();pred=prob>=thresholds(c);add_counts(metric,pred,gt,valid,p)
        for k,roi in enumerate(ROIS):
            if not valid[k]:continue
            a=pred[k];b=gt[k].astype(bool);slice_rows.append(dict(patient=p,index=z,roi=roi,state='positive' if b.any() else 'negative_verified',TP=int((a&b).sum()),FP=int((a&~b).sum()),FN=int((~a&b).sum())))
        if examples<2:
            from Evaluation.make_figures import planar
            planar(s['display_hu'].numpy(),gt,prob,valid,out/f'example_{examples}',f'{split} · {p} · slice{z}');examples+=1
    r=metric.result();r.update(dice_valid_macro=macro(r['roi'],'all_valid_dice'),iou_valid_macro=macro(r['roi'],'all_valid_iou'),split=split,checkpoint_sha256=sha(checkpoint),threshold=c['threshold'],limited_diagnostic=bool(c.get('limit_samples') or c.get('validation_batches')),test_exposure='internal historically exposed' if split=='test' else 'validation only')
    write(out/'metrics.json',r);csvout(out/'metrics_ROI.csv',r['roi']);csvout(out/'metrics_patient.csv',[dict(patient=p,**a) for p,rr in r['patient_metrics'].items() for a in rr]);csvout(out/'metrics_slice.csv',slice_rows)
    return dict(output=str(out.resolve()),samples=r['samples'],dice_valid=r['dice_valid_macro'],dice_positive=r['macro_dice'],limited=r['limited_diagnostic'])
