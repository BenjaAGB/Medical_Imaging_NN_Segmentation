"""CT/prediction figure, optional verified GT, native array orientation and six ROIs."""
import argparse,json
import numpy as np
from Functions.common import repo_path,reject_output
from Inference.dicom_reader import read_ct
from .make_figures import planar

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prediction-dir',required=True);p.add_argument('--dicom-dir',required=True);p.add_argument('--slice',type=int,required=True);p.add_argument('--gt-patient');p.add_argument('--dataset-root',default='Data/Procesados');p.add_argument('--output',required=True);a=p.parse_args();folder=repo_path(a.prediction_dir);info=json.loads((folder/'inference.json').read_text());z=a.slice
 if z not in info['inferred_indices']:raise ValueError('Slice has no prediction under declared coverage')
 hu,_,g,_=read_ct(dicom_dir=repo_path(a.dicom_dir));saved=json.loads((folder/'geometry.json').read_text())
 for key in ['shape','orientation','origin_lps_mm','positions_mm','pixel_spacing_mm']:assert np.allclose(g[key],saved[key]),'Prediction/CT geometry differs'
 prob=np.load(folder/'probabilities.npy',mmap_mode='r')[:,z];gt=np.zeros_like(prob);valid=np.zeros(6,bool)
 if a.gt_patient:
  base=repo_path(a.dataset_root)/'patients'/a.gt_patient;meta=json.loads((base/'metadata.json').read_text())
  for key in ['shape','orientation','origin_lps_mm','positions_mm','pixel_spacing_mm']:assert np.allclose(g[key],meta['geometry'][key]),'GT/CT geometry differs'
  gt=np.load(base/'masks.npy',mmap_mode='r')[:,z];valid=np.asarray(meta['slice_loss_valid'][z],bool)
 output=reject_output(a.output)
 for ext in ['.png','.svg']:
  if output.with_suffix(ext).exists():raise FileExistsError(output.with_suffix(ext))
 output.parent.mkdir(parents=True,exist_ok=True);planar(hu[z],gt,prob,valid,output,f'{a.gt_patient or "CT sin GT"} · slice {z} · {info["edge_policy"]}');print('PNG/SVG saved')
if __name__=='__main__':main()
