"""Independent RTSTRUCT reimport, original CT geometry and prediction comparison."""
import argparse,json
from pathlib import Path
import numpy as np,pydicom
from Functions.common import repo_path,write
from Inference.dicom_reader import read_ct
from .rasterize import reconstruct
from .core import verify_file

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--rtstruct',required=True);p.add_argument('--dicom-dir',required=True);p.add_argument('--prediction-dir');p.add_argument('--series-uid');p.add_argument('--output');a=p.parse_args()
    _,ct,_,_=read_ct(dicom_dir=repo_path(a.dicom_dir),series_uid=a.series_uid);file=repo_path(a.rtstruct)
    if a.prediction_dir:
        pred=repo_path(a.prediction_dir);info=json.loads((pred/'inference.json').read_text());indices=info['inferred_indices'];m=np.load(pred/'predicted_masks.npy',mmap_mode='r')[:,indices];r=verify_file(file,[ct[i] for i in indices],m)
    else:
        rt=pydicom.dcmread(file);m,r=reconstruct(rt,ct);r.update(status='geometry_reimported',pixel_roundtrip_compared=False,ROI_count=len(m),slices=m.shape[1])
    if a.output:write(a.output,r)
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
