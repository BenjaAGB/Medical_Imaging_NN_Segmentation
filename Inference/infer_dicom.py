"""CT DICOM without GT; independent from the training entrypoint."""
import argparse,json
from pathlib import Path
from Functions.common import repo_path,reject_output
from Functions.config import resolve
from Functions.resources import guard_device

def main():
    p=argparse.ArgumentParser(description=__doc__);p.set_defaults(routine='infer',model=None,mode=None,normalization=None)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--model-config',type=Path);p.add_argument('--preset',choices=['baseline_unet5_25d']);p.add_argument('--config',type=Path);p.add_argument('--dicom-dir',type=Path);p.add_argument('--patient');p.add_argument('--dataset-root',type=Path);p.add_argument('--series-uid');p.add_argument('--output',type=Path,required=True);p.add_argument('--device');p.add_argument('--precision',choices=['auto','fp32','bf16','fp16']);p.add_argument('--edge-policy',choices=['strict','replicate_nearest']);p.add_argument('--inference-batch-size',type=int);p.add_argument('--threshold',type=float)
    a=p.parse_args()
    try:
        for k,v in vars(a).items():
            if isinstance(v,Path):setattr(a,k,repo_path(v))
        c,checkpoint=resolve(a)
        if not checkpoint:raise ValueError('--checkpoint or --preset required')
        if bool(a.dicom_dir)==bool(a.patient):raise ValueError('Choose --dicom-dir OR processed-source --patient')
        out=reject_output(a.output);guard_device(c['device'])
        from .core import infer
        result=infer(c,checkpoint,out,a.dicom_dir,repo_path(c['dataset_root']) if a.patient else None,a.patient,a.series_uid);print(json.dumps(result,indent=2))
    except (ValueError,OSError,RuntimeError,ArithmeticError) as e:p.exit(2,f'Error: {e}\n')
if __name__=='__main__':main()
