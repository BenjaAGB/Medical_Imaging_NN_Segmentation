"""Write six AI ROI in a new RTSTRUCT, separately from inference/training."""
import argparse,json
from Functions.common import repo_path,reject_output
from .core import export

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prediction-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--allow-partial',action='store_true');p.add_argument('--template');a=p.parse_args()
    try:
        output=repo_path(a.output)
        # Accept a filename contract while keeping sidecars in a distinct directory.
        if output.suffix.lower()=='.dcm':
            if output.exists():raise FileExistsError(output)
            folder=output.with_suffix('');reject_output(folder);r=export(repo_path(a.prediction_dir),folder,a.allow_partial,repo_path(a.template) if a.template else None);generated=folder/'AI_RESEARCH_RTSTRUCT.dcm';generated.rename(output);r['RTSTRUCT']=str(output);r['sidecar_directory']=str(folder)
        else:reject_output(output);r=export(repo_path(a.prediction_dir),output,a.allow_partial,repo_path(a.template) if a.template else None)
        print(json.dumps(r,indent=2))
    except (ValueError,OSError,RuntimeError) as e:p.exit(2,f'Error: {e}\n')
if __name__=='__main__':main()
