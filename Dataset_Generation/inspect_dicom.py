"""Read-only inventory of source CT/RTSTRUCT; no clinical identifiers on stdout."""
import argparse,json,warnings
from collections import Counter
from Functions.common import repo_path,write
from .inventory import inspect_patient

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',default='Data/Originales');p.add_argument('--output');a=p.parse_args();records=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for folder in sorted(p for p in repo_path(a.source).iterdir() if p.is_dir()):records.append(inspect_patient(folder,folder.name)[0])
    result=dict(patients=len(records),CT_files=sum(r['ct_slices'] for r in records),RTSTRUCT_files=sum(r['rtstructs'] for r in records),multiple_CT_series=sum(r['ct_series']>1 for r in records),missing_contour_references=sum(r['missing_contour_references'] for r in records),ROI_names=dict(Counter(n for r in records for n in r['roi_names'])))
    if a.output:write(a.output,dict(summary=result,patients=records))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
