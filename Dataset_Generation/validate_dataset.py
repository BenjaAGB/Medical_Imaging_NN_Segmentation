"""Independent DICOM/HU/affine verification, indices and voxel validity."""
import argparse,json,warnings
import numpy as np
from Functions.common import repo_path,write,sha,rows
from .exact_validation import verify_with_exact_ties as verify

def validate(root,source=None):
    root=repo_path(root);info=json.loads((root/'dataset_info.json').read_text());source=repo_path(source or info['input'])
    with warnings.catch_warnings():warnings.simplefilter('ignore');r=verify(root,source)
    for row in rows(root/'volumes_3d.csv'):
        base=root/'patients'/row['patient'];meta=json.loads((base/'metadata.json').read_text());v=np.load(root/row['validity_path'])['valid'];expected=np.broadcast_to(np.asarray(meta['slice_loss_valid'],bool).T[:,:,None,None],v.shape);assert np.array_equal(v,expected)
    r['voxel_validity_checked']=True;r['3D_patients']=info['modality_3d']['eligible_volumes'];write(root/'validation.json',r)
    fp={name:sha(root/name) for name in ['dataset_info.json','splits.json','config.json','samples_2d.csv','samples_2_5d.csv','validation.json']};write(root/'fingerprint.json',fp)
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='Data/Procesados');p.add_argument('--source');a=p.parse_args();validate(a.root,a.source)
if __name__=='__main__':main()
