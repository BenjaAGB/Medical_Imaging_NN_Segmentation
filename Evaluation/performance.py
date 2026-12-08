"""Bounded synthetic forward latency, parameters and actual CUDA memory."""
import argparse,json,time
import torch
from types import SimpleNamespace
from Functions.config import resolve,channels
from Functions.resources import guard_device
from Functions.common import repo_path,write
from Inference.core import load_model,autocast

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--device',default='cpu');p.add_argument('--iterations',type=int,default=3);p.add_argument('--output');a=p.parse_args()
    if a.iterations<1:p.error('--iterations must be positive')
    if a.device=='cpu':torch.set_num_threads(2)
    c,w=resolve(SimpleNamespace(routine='inspect',checkpoint=repo_path(a.checkpoint),device=a.device));guard_device(a.device);m=load_model(c,w);shape=(1,channels(c),3,64,64) if c['mode']=='3d' else (1,channels(c),128,128);x=torch.zeros(shape,device=a.device);times=[]
    with torch.inference_mode():
        for i in range(a.iterations+1):
            if a.device.startswith('cuda'):torch.cuda.synchronize()
            t=time.perf_counter()
            with autocast(c):y=m(x)
            if a.device.startswith('cuda'):torch.cuda.synchronize()
            if i:times.append(time.perf_counter()-t)
    r=dict(shape=shape,parameters=sum(p.numel() for p in m.parameters()),mean_forward_seconds=sum(times)/len(times),iterations=len(times),peak_VRAM_bytes=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None,scope='synthetic bounded forward only, not full-volume cost');print(json.dumps(r,indent=2))
    if a.output:write(a.output,r)
if __name__=='__main__':main()
