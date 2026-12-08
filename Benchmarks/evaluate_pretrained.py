"""Independent published-model inference, never training/fine-tuning."""
import argparse,json,importlib
import numpy as np
from Functions.common import repo_path,reject_output,write,ROIS
from Functions.resources import guard_device
from .external_registry import MODELS,available

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=list(MODELS),required=True);p.add_argument('--dicom-dir',required=True);p.add_argument('--series-uid');p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
    if not available(a.model):p.exit(3,'UNAVAILABLE: install optional package and provision licensed published weights\n')
    out=reject_output(a.output);guard_device(a.device);out.mkdir(parents=True,mode=0o700)
    try:
        module=importlib.import_module('Benchmarks.adapters.'+a.model);mask,info=module.infer(repo_path(a.dicom_dir),out,a.device,a.series_uid);np.save(out/'predicted_masks.npy',mask);info.update(model=a.model,ROI_order=ROIS,inference_only=True);write(out/'completed.json',info);print(json.dumps(info,indent=2))
    except (ImportError,FileNotFoundError) as e:write(out/'unavailable.json',dict(status='UNAVAILABLE',reason=type(e).__name__));raise
if __name__=='__main__':main()
