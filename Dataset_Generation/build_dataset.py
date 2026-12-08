"""Generate native 2D/2.5D/3D data using the migrated audited CT/RTSTRUCT code."""
import argparse,json,warnings
from pathlib import Path
import numpy as np,yaml
from Functions.common import ROOT,ROIS,repo_path,write,csvout,sha
from .dicom_rtstruct import process
from .make_2d import write_indices
from .make_3d import make

def build(source,output,config,patients=None,splits_file=None):
    source=repo_path(source).resolve();output=repo_path(output).resolve();c=yaml.safe_load(repo_path(config).read_text())
    if output.exists():raise FileExistsError('Dataset output already exists; use a new version')
    if source in output.parents or output in source.parents or output==source:raise ValueError('Source and output trees must not overlap')
    canonical=source==(ROOT/'Data/Originales').resolve()
    if canonical:
        policy=ROOT/'Data/manifests/review_policy.json'
        if not policy.exists():raise FileNotFoundError('Private canonical policy not provisioned')
        c.update(json.loads(policy.read_text()))
    if c['selected_rois']!=ROIS or c['C']!=6:raise ValueError('Exactly six selected channels required')
    splitfile=repo_path(splits_file or c.get('splits_file','Data/manifests/splits.json'));frozen=json.loads(splitfile.read_text());groups=list(map(set,frozen.values()))
    if any(groups[i]&groups[j] for i in range(len(groups)) for j in range(i)):raise ValueError('Frozen split leakage')
    identity={p:s for s,ps in frozen.items() for p in ps};folders=sorted(p for p in source.iterdir() if p.is_dir());selected=[p for p in folders if patients is None or p.name in patients]
    if not selected:raise ValueError('No requested patients')
    if any(p.name not in identity for p in selected):raise ValueError('Unknown patient identity; provide a frozen split manifest, never reshuffle')
    output.mkdir(parents=True,mode=0o700);(output/'patients').mkdir();report=output/'reports';report.mkdir();write(output/'config.json',c)
    results=[];warnings_count=0
    for folder in selected:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');r=process(folder,folder.name,output,ROIS,c)
        warnings_count+=len(caught);results.append(r);print(r['patient'],r['status'],r['samples_2d'],r['samples_2_5d'],flush=True)
    included={r['patient'] for r in results if r['status']!='excluded'};splits={s:[p for p in ps if p in included] for s,ps in frozen.items()};write(output/'splits.json',splits);split_for={p:s for s,ps in splits.items() for p in ps}
    n2=write_indices(output,results,split_for,'2d');n25=write_indices(output,results,split_for,'2_5d');v3=make(output,splits,c.get('patch_depth',8),c.get('patch_side',128))
    manifest=dict(run_id=c.get('run_id','portable_v2'),channels=ROIS,input=str(source),output=str(output),report=str(report),config=c,processed_patients=len(included),excluded_patients=len(results)-len(included),samples_2d=n2,samples_2_5d=n25,modality_3d=v3,split_patients=splits,source_policy='UID-first, physical geometry constrained, source-sealed nested decisions; no inferred aliases',DICOM_metadata_warnings=warnings_count,clinical_validation=False)
    write(output/'dataset_info.json',manifest);write(output/'dataset_manifest.json',manifest);write(output/'dataset_report.json',results)
    csvout(output/'excluded_cases.csv',[dict(patient=r['patient'],reason=r['reason']) for r in results if r['status']=='excluded'])
    csvout(output/'patient_splits.csv',[dict(patient=p,split=s) for s,ps in splits.items() for p in ps]);roi=[];geo=[]
    for p in sorted(included):
        m=json.loads((output/'patients'/p/'metadata.json').read_text());g=m['geometry'];geo.append(dict(patient=p,slices=g['shape'][0],spacing_min_mm=float(np.min(np.diff(g['positions_mm']))),spacing_max_mm=float(np.max(np.diff(g['positions_mm']))),abnormal_edges=len(g['abnormal_edges'])))
        for z,states in enumerate(m['slice_channel_states']):
            for k,name in enumerate(ROIS):roi.append(dict(patient=p,index=z,roi=name,state=states[k],loss_valid=m['slice_loss_valid'][z][k]))
    csvout(output/'roi_validity.csv',roi);csvout(output/'geometry_report.csv',geo)
    write(output/'validation.json',dict(status='pending_independent_verification'))
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',default='Data/Originales');p.add_argument('--output',default='Data/Procesados');p.add_argument('--config',default='configs/dataset_build.yaml');p.add_argument('--patients',nargs='+');p.add_argument('--splits');a=p.parse_args();r=build(a.source,a.output,a.config,a.patients,a.splits);print(json.dumps({k:r[k] for k in ['processed_patients','samples_2d','samples_2_5d']},indent=2))
if __name__=='__main__':main()
