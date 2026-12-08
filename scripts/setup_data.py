"""Copy private CT/RTSTRUCT folders with byte hashes; never symlink or overwrite."""
import argparse,json,shutil
from pathlib import Path
from Functions.common import repo_path,sha,write

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path);p.add_argument('--output',default='Data/Originales');p.add_argument('--dry-run',action='store_true');a=p.parse_args();target=repo_path(a.output)
    if target.exists() and any(target.iterdir()):raise FileExistsError('Destination contains data; provision a new version')
    files=[f for f in a.source.rglob('*') if f.is_file()];size=sum(f.stat().st_size for f in files)
    if shutil.disk_usage(target.parent if target.parent.exists() else repo_path('.')).free<size*1.1:raise OSError('Insufficient space for verified private copy')
    if a.dry_run:print(json.dumps(dict(files=len(files),bytes=size,copy=False)));return
    records=[]
    for f in files:
        relative=f.relative_to(a.source);dest=target/relative;dest.parent.mkdir(parents=True,exist_ok=True);digest=sha(f);shutil.copy2(f,dest);assert sha(dest)==digest;records.append(dict(path=str(relative),bytes=dest.stat().st_size,sha256=digest))
    write('Data/manifests/provisioned_copy.json',dict(files=records,bytes=size,source_changed=False))
if __name__=='__main__':main()
