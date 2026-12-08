"""Load indexed samples without copying the full volumes into each sample."""
import json
from pathlib import Path
import numpy as np


def load_sample(root, row, mode='2d'):
    root=Path(root)
    ct=np.load(root/row['ct_path'], mmap_mode='r')
    masks=np.load(root/row['masks_path'], mmap_mode='r')
    z=int(row['central_index'])
    neighbors=json.loads(row['neighbor_indices'])
    image=ct[z:z+1] if mode=='2d' else ct[neighbors]
    target=masks[:,z]
    valid=np.asarray(json.loads(row['loss_valid']),dtype=bool)
    return image,target,valid
