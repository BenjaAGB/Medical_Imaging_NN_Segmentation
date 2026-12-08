"""Counts and explicitly separated positive-object vs verified-negative metrics."""
from collections import defaultdict
import numpy as np
import torch
from Training.indexed_data import ROIS


def safe_ratio(a,b):return float(a/b) if b else None


def summarize(a):
    tp,fp,fn,ptp,pfp,pfn,valid,pos,neg,negfp,negpixels,negdet,ignored=map(int,a)
    return {'TP':tp,'FP':fp,'FN':fn,'positive_TP':ptp,'positive_FP':pfp,'positive_FN':pfn,
       'dice':safe_ratio(2*ptp,2*ptp+pfp+pfn) if pos else None,
       'iou':safe_ratio(ptp,ptp+pfp+pfn) if pos else None,
       'precision':safe_ratio(tp,tp+fp),'recall':safe_ratio(tp,tp+fn),
       'all_valid_dice':safe_ratio(2*tp,2*tp+fp+fn) if pos else None,
       'all_valid_iou':safe_ratio(tp,tp+fp+fn) if pos else None,
       'valid_slices':valid,'positive_slices':pos,'negative_slices':neg,'ignored_slices':ignored,
       'negative_FP_pixels':negfp,'negative_pixels':negpixels,'negative_detected_slices':negdet,
       'negative_pixel_FPR':safe_ratio(negfp,negpixels),'negative_slice_detection_rate':safe_ratio(negdet,neg),
       'HD95_mm':None}


def macro(rows,key):
    vals=[r[key] for r in rows if r[key] is not None]
    return float(np.mean(vals)) if vals else None


class Metrics:
    def __init__(self,threshold=.5):self.threshold=threshold;self.counts=defaultdict(lambda:np.zeros((6,13),np.int64));self.samples=0
    @torch.no_grad()
    def update(self,logits,target,valid,patients):
        pred=logits.float().sigmoid()>=self.threshold;gt=target>.5;v=valid.bool();dims=(-2,-1)
        tp=(pred&gt).sum(dims);fp=(pred&~gt).sum(dims);fn=(~pred&gt).sum(dims)
        positive=gt.any(dim=-1).any(dim=-1)&v;negative=~gt.any(dim=-1).any(dim=-1)&v
        pixels=target.shape[-1]*target.shape[-2]
        data=torch.stack([tp*v,fp*v,fn*v,tp*positive,fp*positive,fn*positive,v,positive,negative,
              fp*negative,negative*pixels,(fp>0)&negative,~v],-1)
        data=data.cpu().numpy().astype(np.int64)
        for p,row in zip(patients,data):self.counts[p][:,:13]+=row
        self.samples+=len(patients)
    def result(self):
        total=sum(self.counts.values(),np.zeros((6,13),np.int64))
        overall=[{'roi':c,**summarize(total[k,:13])} for k,c in enumerate(ROIS)]
        patients={p:[{'roi':c,**summarize(a[k,:13])} for k,c in enumerate(ROIS)] for p,a in sorted(self.counts.items())}
        patient_macros=[macro(rs,'dice') for rs in patients.values()];values=np.asarray([x for x in patient_macros if x is not None])
        rng=np.random.default_rng(42)
        interval=np.quantile(rng.choice(values,(2000,len(values)),replace=True).mean(1),[.025,.975]).tolist() if len(values) else None
        return {'roi':overall,'macro_dice':macro(overall,'dice'),'macro_iou':macro(overall,'iou'),
          'patient_metrics':patients,'patients':len(patients),'samples':self.samples,
          'patient_macro_mean':float(values.mean()) if len(values) else None,'patient_macro_std':float(values.std(ddof=1)) if len(values)>1 else None,
          'patient_bootstrap_95CI':interval,'primary_metric':'macro positive-GT-slice pooled Dice per ROI; omit ROI with no positive GT',
          'negative_policy':'no Dice=1 for empty GT; pixel FPR and detected-negative-slice rate separately',
          'HD95_reason':'Not implemented: partial/unknown slices preclude an unqualified native-volume surface metric.'}
