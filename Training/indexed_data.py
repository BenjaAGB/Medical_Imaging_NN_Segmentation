"""Native-grid read-only indexed dataset with explicit ROI/slice validity."""
import csv,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

ROIS=['VEJIGA','RECTO','BULBO','FEMUR DER','FEMUR IZQ','VS']
DEFAULT_ROOT=Path(__file__).resolve().parents[1]/'Data/Procesados'


class CTDataset(Dataset):
    def __init__(self,root,split,mode='2d',window_center=40.,window_width=400.,limit=None,preprocessing=None):
        self.root=Path(root).resolve();self.mode=mode;self.center=window_center;self.width=window_width;self._cache={};self.preprocessing=preprocessing
        if mode not in ['2d','2_5d'] or window_width<=0:raise ValueError('Invalid mode/window')
        info=json.loads((self.root/'dataset_info.json').read_text())
        if info['channels']!=ROIS:raise ValueError('Six-channel order mismatch')
        if json.loads((self.root/'validation.json').read_text())['status']!='passed':raise ValueError('Dataset unverified')
        self.splits=json.loads((self.root/'splits.json').read_text());sets=[set(x) for x in self.splits.values()]
        if any(sets[i]&sets[j] for i in range(len(sets)) for j in range(i)):raise ValueError('Patient leakage')
        with (self.root/f'samples_{mode}.csv').open() as f:self.rows=[r for r in csv.DictReader(f) if r['split']==split]
        self.split=split
        for r in self.rows:
            if r['patient'] not in self.splits[split]:raise ValueError('Index/split mismatch')
            if len(json.loads(r['loss_valid']))!=6:raise ValueError('Invalid channel validity')
            for k in ['ct_path','masks_path','metadata_path']:
                p=(self.root/r[k]).resolve()
                if self.root not in p.parents or not p.is_file():raise ValueError('Unsafe or missing sample path')
        if limit:self.rows=self.rows[:limit]
        if not self.rows:raise ValueError('Empty partition')

    def __len__(self):return len(self.rows)

    def __getitem__(self,i):
        r=self.rows[i];p=r['patient'];z=int(r['central_index'])
        if p not in self._cache:
            self._cache[p]=(np.load(self.root/r['ct_path'],mmap_mode='r'),np.load(self.root/r['masks_path'],mmap_mode='r'),json.loads((self.root/r['metadata_path']).read_text()))
        ct,masks,meta=self._cache[p];ns=json.loads(r['neighbor_indices'])
        valid=np.asarray(json.loads(r['loss_valid']),bool)
        if valid.tolist()!=meta['slice_loss_valid'][z]:raise ValueError('Persisted validity mismatch')
        if self.mode=='2_5d':
            positions=np.asarray(meta['geometry']['positions_mm']);delta=positions[ns]-positions[z]
            if len(ns)!=3 or ns[1]!=z or not (-5<=delta[0]<0<delta[2]<=5):raise ValueError('Invalid physical context')
        else:ns=[z]
        x=np.array(ct[ns],dtype=np.float32,copy=True)
        from Functions.normalization import transform_hu
        x=transform_hu(x,self.preprocessing or {'window_center':self.center,'window_width':self.width})
        return {'image':torch.from_numpy(x),'target':torch.from_numpy(np.array(masks[:,z],dtype=np.float32,copy=True)),
         'valid':torch.from_numpy(valid.copy()),'patient':p,'index':z,
         'display_hu':torch.from_numpy(np.array(ct[z],dtype=np.float32,copy=True)),
         'offsets':torch.tensor([float(r.get('left_offset_mm') or 0),float(r.get('right_offset_mm') or 0)])}
