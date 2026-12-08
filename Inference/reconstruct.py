"""Validate saved probabilities/masks against their original CT geometry."""
import argparse,json
import numpy as np
from Functions.common import repo_path,write

def verify(folder):
 p=repo_path(folder);g=json.loads((p/'geometry.json').read_text());info=json.loads((p/'inference.json').read_text());prob=np.load(p/'probabilities.npy',mmap_mode='r');mask=np.load(p/'predicted_masks.npy',mmap_mode='r');coverage=np.load(p/'coverage.npy');assert prob.shape==mask.shape==(6,*g['shape']);assert coverage.shape==(g['shape'][0],);assert coverage.tolist()==[z in info['inferred_indices'] for z in range(len(coverage))];assert np.isfinite(prob[:,coverage]).all();assert np.isnan(prob[:,~coverage]).all();threshold=np.asarray(info['threshold'],np.float32);threshold=threshold[:,None,None,None] if threshold.ndim else threshold;assert np.array_equal(mask[:,coverage],prob[:,coverage]>=threshold);assert not mask[:,~coverage].any()
 return dict(status='PASSED',shape=list(mask.shape),inferred=int(coverage.sum()),uninferred=int((~coverage).sum()),native_order=True,unknown_coverage_not_background=True,experimental=info['edge_policy']!='strict')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prediction-dir',required=True);p.add_argument('--output');a=p.parse_args();r=verify(a.prediction_dir)
 if a.output:write(a.output,r)
 print(json.dumps(r,indent=2))
if __name__=='__main__':main()
