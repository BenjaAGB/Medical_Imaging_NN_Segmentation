"""Portable paths, audit records and direct masked binary metrics."""
import csv,hashlib,json,os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'outputs/cache/matplotlib'))
DATA=ROOT/'Data/Procesados'
ROIS=['VEJIGA','RECTO','BULBO','FEMUR DER','FEMUR IZQ','VS']

def repo_path(path):
    p=Path(path)
    return p if p.is_absolute() else ROOT/p

def portable_path(path):
    p=Path(path)
    if p.is_absolute():
        try:return p.relative_to(ROOT).as_posix()
        except ValueError:return str(p)
    return p.as_posix()

def portable(value):
    if isinstance(value,Path):return portable_path(value)
    if isinstance(value,str) and value.startswith(str(ROOT)+os.sep):return portable_path(value)
    if isinstance(value,dict):return {k:portable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [portable(v) for v in value]
    if isinstance(value,np.generic):return value.item()
    return value

def sha(path):
    h=hashlib.sha256()
    with repo_path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()

def write(path,value):
    path=repo_path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(portable(value),indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def rows(path):
    with repo_path(path).open() as f:return list(csv.DictReader(f))

def csvout(path,data):
    if not data:return
    with repo_path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(portable(data))

def add_counts(metric,pred,target,valid,patient):
    for k in range(6):
        if not valid[k]:metric.counts[patient][k,12]+=1;continue
        p=np.asarray(pred[k],bool);g=np.asarray(target[k],bool)
        tp=int((p&g).sum());fp=int((p&~g).sum());fn=int((~p&g).sum());pos=bool(g.any());neg=not pos
        metric.counts[patient][k]+=np.array([tp,fp,fn,tp if pos else 0,fp if pos else 0,fn if pos else 0,1,int(pos),int(neg),fp if neg else 0,g.size if neg else 0,int(neg and fp>0),0])
    metric.samples+=1

def reject_output(path,existing=False):
    p=repo_path(path).resolve()
    for protected in [ROOT/'Data',ROOT/'checkpoints']:
        if p==protected or protected in p.parents:raise ValueError('Output overlaps protected originals/checkpoints')
    if p.exists() and not existing:raise FileExistsError('Output exists; choose a new directory')
    return p
