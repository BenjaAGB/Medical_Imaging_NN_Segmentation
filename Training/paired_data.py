"""Paired native-grid central planes; physical context never selected using GT."""
import json
from collections import defaultdict
import numpy as np
from Training.indexed_data import CTDataset
from Functions.sampling import MixedSampler
from Functions.affine import SamplingIntervention


def neighbors(meta, z, maximum=5.):
    g=meta['geometry']; p=np.asarray(g['positions_mm'],float)
    # Metadata is produced by the series/grid verifier. Reject invalid edges too.
    d=p-p[z]; chosen=[]
    for sign in (-1,1):
        candidates=np.flatnonzero((sign*d>1e-6)&(sign*d<=maximum+1e-6))
        if not len(candidates):return None
        distance=np.min(abs(d[candidates])); nearest=candidates[np.isclose(abs(d[candidates]),distance,atol=1e-6,rtol=0)]
        if len(nearest)!=1:return None
        i=int(nearest[0]); lo,hi=sorted((i,z))
        if not all(g.get('physical_context_edges',g['valid_context_edges'])[lo:hi]):return None
        chosen.append(i)
    return [chosen[0],z,chosen[1]]


class PairedDataset(CTDataset):
    """Both modalities take their positive centers from the exact 2.5D CSV."""
    def __init__(self,root,split,mode='2d',**kwargs):
        super().__init__(root,split,'2_5d',**kwargs)
        self.mode=mode;metadata={}
        for row in self.rows:
            if row['patient'] not in metadata:metadata[row['patient']]=json.loads((self.root/row['metadata_path']).read_text())
            m=metadata[row['patient']];z=int(row['central_index'])
            if neighbors(m,z)!=json.loads(row['neighbor_indices']):raise ValueError('Physical context mismatch')


class PairedMixedSampler(MixedSampler):
    """Reuse fixed natural4/stratified3/negative1 draws, with paired pools."""
    def __init__(self,c,root,out):
        from pathlib import Path
        self.c=c;self.trace=Path(out)/'sampling_actual.jsonl'
        source=SamplingIntervention.__new__(SamplingIntervention)
        source.ds=PairedDataset(root,'train',c['mode'],preprocessing=c)
        source.pool=defaultdict(lambda:defaultdict(list));source.negatives=defaultdict(list)
        metadata={p:json.loads((Path(root)/'patients'/p/'metadata.json').read_text()) for p in source.ds.splits['train']}
        for i,r in enumerate(source.ds.rows):
            z=int(r['central_index']);m=metadata[r['patient']]
            for k,state in enumerate(m['slice_channel_states'][z]):
                if state=='positive' and m['slice_loss_valid'][z][k]:source.pool[k][r['patient']].append(i)
        for p,m in metadata.items():
            for z,(states,valid) in enumerate(zip(m['slice_channel_states'],m['slice_loss_valid'])):
                ns=neighbors(m,z)
                if ns is None or not all(valid) or not all(s=='negative_verified' for s in states):continue
                pos=np.asarray(m['geometry']['positions_mm']);source.negatives[p].append(len(source.ds.rows))
                source.ds.rows.append({'patient':p,'split':'train','ct_path':f'patients/{p}/ct.npy','masks_path':f'patients/{p}/masks.npy','metadata_path':f'patients/{p}/metadata.json','central_index':str(z),'neighbor_indices':json.dumps(ns),'loss_valid':json.dumps(valid),'left_offset_mm':str(pos[ns[0]]-pos[z]),'right_offset_mm':str(pos[ns[2]]-pos[z])})
        if len(source.pool)!=6 or (c['sampler']=='mixed' and not source.negatives):raise ValueError('Incomplete required paired sampling pools')
        self.source=source
