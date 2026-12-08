"""Native-volume eligibility and voxel-valid labels; no GT interpolation."""
import json
import numpy as np
from Functions.common import csvout

def make(output,splits,depth=8,side=128):
    patients=[];patches=[];exclusions=[]
    for split,ps in splits.items():
        for p in ps:
            base=output/'patients'/p;m=json.loads((base/'metadata.json').read_text());g=m['geometry'];shape=g['shape'];spacing=np.diff(g['positions_mm']);reason=''
            # validate_series already proved common frame/orientation/XY grid.
            # Legacy valid_context_edges describes REGULAR spacing, not plane compatibility.
            g['physical_context_edges']=[True]*(shape[0]-1)
            (base/'metadata.json').write_text(json.dumps(m,indent=2))
            if shape[0]<depth:reason='volume shorter than native patch depth'
            elif np.ptp(spacing)>.05 or np.any(spacing<=0) or not all(g['valid_context_edges']):reason='not one regular compatible native lattice'
            elif shape[1]%side or shape[2]%side:reason='XY does not tile native patches without resampling'
            valid=np.asarray(m['slice_loss_valid'],bool).T[:,:,None,None]
            np.savez_compressed(base/'voxel_validity.npz',valid=np.broadcast_to(valid,(6,*shape)))
            patients.append(dict(patient=p,split=split,eligible=not bool(reason),reason=reason,ct_path=f'patients/{p}/ct.npy',masks_path=f'patients/{p}/masks.npy',validity_path=f'patients/{p}/voxel_validity.npz',geometry_path=f'patients/{p}/metadata.json'))
            if reason:exclusions.append(dict(patient=p,split=split,reason=reason));continue
            zs=list(range(0,shape[0]-depth+1,max(1,depth//2)))
            if zs[-1]!=shape[0]-depth:zs.append(shape[0]-depth)
            for z in zs:
                for y in range(0,shape[1],side):
                    for x in range(0,shape[2],side):patches.append(dict(patient=p,split=split,z_start=z,y_start=y,x_start=x,depth=depth,height=side,width=side,ct_path=f'patients/{p}/ct.npy',masks_path=f'patients/{p}/masks.npy',validity_path=f'patients/{p}/voxel_validity.npz'))
    csvout(output/'volumes_3d.csv',patients);csvout(output/'samples_3d.csv',patches);csvout(output/'excluded_3d.csv',exclusions)
    return dict(eligible_volumes=sum(p['eligible'] for p in patients),excluded=exclusions,patches=len(patches),patch_shape=[depth,side,side],validity='independent six-channel voxel mask, broadcast from verified slice states; unknown never background')
