"""Evaluate saved native-volume predictions only where GT AND coverage are valid."""
import argparse,json
import numpy as np
from Functions.common import repo_path,reject_output,write,add_counts,csvout
from Functions.metrics import Metrics

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prediction-dir',required=True);p.add_argument('--patient',required=True);p.add_argument('--dataset-root',default='Data/Procesados');p.add_argument('--output',required=True);a=p.parse_args();out=reject_output(a.output);base=repo_path(a.dataset_root)/'patients'/a.patient;pred=repo_path(a.prediction_dir);info=json.loads((pred/'inference.json').read_text());mask=np.load(pred/'predicted_masks.npy',mmap_mode='r');gt=np.load(base/'masks.npy',mmap_mode='r');m=json.loads((base/'metadata.json').read_text());assert mask.shape==gt.shape;metric=Metrics()
    for z in info['inferred_indices']:add_counts(metric,mask[:,z],gt[:,z],m['slice_loss_valid'][z],a.patient)
    r=metric.result();r.update(scope='all inferred native planes with verified GT, NOT the indexed-positive-center protocol',excluded_uninferred=len(info['not_inferred_indices']));out.mkdir(parents=True);write(out/'metrics.json',r);csvout(out/'metrics_ROI.csv',r['roi']);print(json.dumps(dict(samples=r['samples'],macro_positive=r['macro_dice'])))
if __name__=='__main__':main()
