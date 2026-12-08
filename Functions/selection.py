import numpy as np
from Functions.common import ROIS

def joint_score(metrics):
    r=metrics['roi']
    if [s['roi'] for s in r]!=ROIS or any(s['all_valid_dice'] is None or s['recall'] is None or s['negative_slice_detection_rate'] is None for s in r):
        raise ValueError('joint_v1 requires fixed six evaluable ROI; no denominator substitution')
    return float(.5*np.mean([s['all_valid_dice'] for s in r])+.2*min(r[2]['recall'],r[5]['recall'])+.2*np.mean([s['recall'] for s in r])+.1*(1-np.mean([s['negative_slice_detection_rate'] for s in r])))

