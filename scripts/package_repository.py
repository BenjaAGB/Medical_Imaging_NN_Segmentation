"""Explicit local public ZIP or private TAR; never publishes or follows symlinks."""
import argparse,tarfile,zipfile,shutil
from pathlib import Path
from Functions.common import ROOT,repo_path,reject_output
from scripts.check_github_safety import candidates,check

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--kind',choices=['public','private'],required=True);p.add_argument('--output',required=True);p.add_argument('--include-processed',action='store_true');a=p.parse_args();output=reject_output(a.output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    files=list(candidates())
    if a.kind=='public':
        if check()['errors']:raise ValueError('Safety scan failed')
        with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as f:
            for path in files:f.write(path,'nn_segmentation_ct/'+path.relative_to(ROOT).as_posix())
    else:
        for folder in ['Data/Originales','Data/manifests','checkpoints']+(['Data/Procesados'] if a.include_processed else []):
            files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file())
        if any(p.is_symlink() for p in files):raise ValueError('Symlinks forbidden')
        if shutil.disk_usage(output.parent).free<sum(p.stat().st_size for p in set(files))*1.05:raise OSError('Insufficient space for private TAR')
        with tarfile.open(output,'x') as f:
            for path in sorted(set(files)):f.add(path,arcname='nn_segmentation_ct/'+path.relative_to(ROOT).as_posix(),recursive=False)
    output.chmod(0o600);print(a.kind,output.name,'files',len(set(files)))
if __name__=='__main__':main()
