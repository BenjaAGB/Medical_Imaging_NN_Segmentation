"""Patient partitions and nearest eligible physical CT neighbors."""
import numpy as np


def split_patients(patients, seed=42, fractions=(0.7,0.15,0.15), fixed=None):
    order=np.random.default_rng(seed).permutation(sorted(patients)).tolist()
    n=len(order); train=int(n*fractions[0]); val=int(n*fractions[1])
    if fixed is None:
        return {'train':order[:train],'val':order[train:train+val],'test':order[train+val:]}
    labels=['train','val','test'];target={'train':train,'val':val,'test':n-train-val}
    if any(v not in labels for v in fixed.values()):raise ValueError('Unknown fixed patient split')
    groups={s:[p for p in sorted(patients) if fixed.get(p)==s] for s in labels}
    if any(len(groups[s])>target[s] for s in labels):raise ValueError('Fixed holdout exceeds split quota; explicit policy required')
    remaining=[p for p in order if p not in fixed];offset=0
    for label in labels:
        count=target[label]-len(groups[label]);groups[label].extend(remaining[offset:offset+count]);offset+=count
    if offset!=len(remaining):raise ValueError('Fixed split allocation failed')
    return groups


def physical_neighbors(z, geometry, limit=5.0):
    """Nearest compatible slice per side along the signed IOP cross-product normal.

    Compatibility is guaranteed by validate_series; optional eligibility flags
    allow explicit rejection of individual grids without assuming adjacent indices.
    Duplicate coordinates and nearest-distance ties are ambiguous, never rounded.
    """
    positions=np.asarray(geometry['positions_mm'],float)
    compatible=np.asarray(geometry.get('compatible_slices',[True]*len(positions)),bool)
    if not compatible[z]: return None,'incompatible central geometry'
    delta=positions-positions[z]
    if np.any((np.arange(len(delta))!=z)&np.isclose(delta,0,atol=1e-6,rtol=0)):
        return None,'ambiguous duplicate central plane'
    neighbors=[]
    for sign,label in [(-1,'left'),(1,'right')]:
        candidates=np.flatnonzero((sign*delta>1e-6)&compatible)
        if not len(candidates): return None,f'missing compatible {label} neighbor'
        nearest=float(np.min(sign*delta[candidates]))
        ties=candidates[np.isclose(sign*delta[candidates],nearest,atol=1e-6,rtol=0)]
        if len(ties)!=1: return None,f'ambiguous {label} neighbor'
        if nearest>limit: return None,f'{label} neighbor exceeds {limit:g} mm'
        neighbors.append(int(ties[0]))
    return [neighbors[0],z,neighbors[1]],'accepted nearest compatible physical neighbors'


def sample_indices(masks, quality, channels, geometry, config):
    selected=config['selected_rois']
    eligible=[k for k,c in enumerate(channels) if c not in config['exclude_selection_rois'] and (selected is None or c in selected)]
    positive=np.zeros(masks.shape[1],bool)
    for k in eligible:
        valid=np.asarray(quality[k].get('slice_loss_valid',[quality[k]['reliable']]*masks.shape[1]),bool)
        positive|=masks[k].any(axis=(1,2))&valid
    centers=np.flatnonzero(positive).tolist()
    if config['context_slices']!=3: raise ValueError('physical neighbor policy currently requires context_slices=3')
    contexts={}; rejected=[]
    for z in centers:
        neighbors,reason=physical_neighbors(z,geometry,config.get('max_neighbor_distance_mm',5.0))
        if neighbors is None: rejected.append({'z':z,'reason':reason})
        else: contexts[z]=neighbors
    return centers,contexts,rejected
