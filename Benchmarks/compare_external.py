"""Compare saved external predictions on identical verified patient/ROI centers."""
import argparse,json
import numpy as np,yaml
from Functions.common import repo_path,reject_output,rows,write,csvout,add_counts,ROIS
from Functions.metrics import Metrics

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args();cfg=yaml.safe_load(repo_path(a.config).read_text());out=reject_output(a.output);root=repo_path(cfg.get('dataset_root','Data/Procesados'));index=rows(root/'samples_2_5d.csv');results=[]
    for model in cfg['models']:
        metric=Metrics()
        for patient in cfg['patients']:
            folder=repo_path(model['prediction']) if 'prediction' in model and len(cfg['patients'])==1 else repo_path(model['prediction_root'])/patient;info=json.loads((folder/model.get('manifest','completed.json')).read_text());supported=model.get('supported',info.get('supported',info.get('ROIs',[])));pred=np.load(folder/'predicted_masks.npy',mmap_mode='r');gt=np.load(root/'patients'/patient/'masks.npy',mmap_mode='r');meta=json.loads((root/'patients'/patient/'metadata.json').read_text())
            for r in index:
                if r['patient']!=patient or r['split']!='val':continue
                z=int(r['central_index']);valid=np.array(meta['slice_loss_valid'][z])&np.array([roi in supported for roi in ROIS]);add_counts(metric,pred[:,z],gt[:,z],valid,patient)
        m=metric.result();results.extend(dict(model=model['name'],patients=len(cfg['patients']),samples=m['samples'],**r) for r in m['roi'] if r['roi'] in supported)
    out.mkdir(parents=True);csvout(out/'comparison_ROI.csv',results);write(out/'comparison.json',dict(results=results,not_macro6_for_external=True,GT_unknown_excluded=True,training=False));print(json.dumps(results,indent=2))
if __name__=='__main__':main()
