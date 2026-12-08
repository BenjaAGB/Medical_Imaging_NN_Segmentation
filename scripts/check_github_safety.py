"""Inspect only this repository's publishable candidates; never stages files."""
import argparse,json,subprocess,re
from pathlib import Path
from Functions.common import ROOT,write
PRIVATE={'Data','checkpoints','outputs','reports','.git','__pycache__','.pytest_cache','build','dist','.cache','cache','.venv','venv','.ipynb_checkpoints'}
SAFE_READMES={'Data/README.md','checkpoints/README.md'}

def candidates(root=ROOT):
    for p in sorted(root.rglob('*')):
        rel=p.relative_to(root)
        if any(x in PRIVATE or x.endswith('.egg-info') for x in rel.parts) and rel.as_posix() not in SAFE_READMES:continue
        if p.is_file():yield p

def check(root=ROOT):
    errors=[];files=list(candidates(root))
    for p in files:
        rel=p.relative_to(root).as_posix()
        if p.is_symlink():
            errors.append(rel+': symlink');continue
        if p.suffix.lower() not in {'.py','.md','.txt','.toml','.yaml','.yml','.json'} and p.name not in {'.gitignore','.gitattributes','LICENSE','NOTICE'}:errors.append(rel+': extension outside public source allowlist')
        if p.stat().st_size>2*1024**2:errors.append(rel+': size>2MiB')
        with p.open('rb') as stream:
            header=stream.read(132)
        if header[128:132]==b'DICM':errors.append(rel+': DICOM content, regardless of extension')
        if any(rel.lower().endswith(s) for s in ['.dcm','.nii','.nii.gz','.npy','.npz','.pth','.pt','.ckpt','.safetensors','.onnx','.h5','.hdf5','.mha','.mhd','.nrrd','.log','.pkl','.pem','.key']):errors.append(rel+': private suffix')
        if p.suffix in {'.py','.yaml','.yml','.json','.md','.toml','.txt'}:
            text=p.read_text(errors='replace')
            if '/'+ 'data2/' in text or '/'+ 'home/' in text or 'sys.path.'+'insert(' in text:errors.append(rel+': hardcoded runtime path/import injection')
            if re.search(r'AKIA[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{30,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',text):errors.append(rel+': possible credential')
            if p.suffix in {'.json','.yaml','.yml','.csv','.md'} and re.search(r'(?<![\d.])\d(?:\.\d+){9,}(?![\d.])',text):errors.append(rel+': possible private DICOM UID')
    if (root/'.git').is_dir():
        tracked=subprocess.check_output(['git','-C',str(root),'ls-files','-z'],text=True).split('\0')
        allowed={p.relative_to(root).as_posix() for p in files}
        errors.extend('tracked private path:'+p for p in tracked if p and p not in allowed)
        remotes=subprocess.check_output(['git','-C',str(root),'remote'],text=True).strip()
    else:remotes='N/D (not initialized)'
    return dict(status='PASSED' if not errors else 'FAILED',publishable_files=len(files),errors=errors,remote_configured=bool(remotes and not remotes.startswith('N/D')),note='Conservative path/extension/size scan, not a legal or comprehensive PHI review. Private assets excluded; manual review before publication.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output');a=p.parse_args();r=check()
    if a.output:write(a.output,r)
    print(json.dumps(r,indent=2));raise SystemExit(bool(r['errors']))
if __name__=='__main__':main()
