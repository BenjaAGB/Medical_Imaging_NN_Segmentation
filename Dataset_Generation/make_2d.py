"""Write positive verified native central planes, without duplicating HU arrays."""
import json,csv
from Functions.common import csvout

def write_indices(output,results,split_for,mode):
    data=[]
    for r in results:
        if r['status']=='excluded':continue
        patient=r['patient'];meta=json.loads((output/'patients'/patient/'metadata.json').read_text())
        for z in r['centers']:
            if mode=='2_5d' and z not in r['contexts']:continue
            record=dict(patient=patient,split=split_for[patient],ct_path=f'patients/{patient}/ct.npy',masks_path=f'patients/{patient}/masks.npy',metadata_path=f'patients/{patient}/metadata.json',central_index=z,neighbor_indices=json.dumps([z] if mode=='2d' else r['contexts'][z]),loss_valid=json.dumps(meta['slice_loss_valid'][z]),channel_states=json.dumps(meta['slice_channel_states'][z]),inclusion_reason='positive reliable expert ROI of interest',left_index='',right_index='',left_offset_mm='',right_offset_mm='')
            if mode=='2_5d':record.update({k:v for k,v in meta['context_details'][str(z)].items() if k in ['left_index','right_index','left_offset_mm','right_offset_mm']})
            data.append(record)
    csvout(output/f'samples_{mode}.csv',data)
    return len(data)
