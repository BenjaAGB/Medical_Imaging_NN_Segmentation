"""Bounded real-train diagnostic; small widths/crops, never a historical retraining."""
import argparse,json
import numpy as np,torch
from Functions.common import repo_path,reject_output,write
from Functions.config import DEFAULT,create_model
from Functions.losses import masked_loss
from Functions.reproducibility import seed_all
from Training.datasets import PairedDataset

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset-root',default='Data/Procesados');p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=30);a=p.parse_args();out=reject_output(a.output);out.mkdir(parents=True);torch.set_num_threads(2);root=repo_path(a.dataset_root);c=DEFAULT|dict(sampler='natural',base_channels=2,max_channels=16,pelvi_depth=2,blocks=1,precision='fp32',amp=False)
 ds=PairedDataset(root,'train','2_5d',preprocessing=c);sample=next(s for s in ds if s['valid'][2] and s['target'][2].any());yx=torch.nonzero(sample['target'][2]).float().mean(0).int();y=int(yx[0].clamp(32,sample['image'].shape[-2]-32));x=int(yx[1].clamp(32,sample['image'].shape[-1]-32));xx=sample['image'][None,:,y-32:y+32,x-32:x+32];yy=sample['target'][None,:,y-32:y+32,x-32:x+32];v=sample['valid'][None];result=[]
 for name in ['unet5_control','pelvinext_conv_only','pelvinext_bottleneck_attention']:
  seed_all(43);net=create_model(c|{'model':name});opt=torch.optim.AdamW(net.parameters(),lr=.003);losses=[]
  for i in range(a.steps):
   opt.zero_grad();z=net(xx);loss=masked_loss(z,yy,v,c);loss.backward();assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None);opt.step();losses.append(float(loss.detach()))
  assert losses[-1]<losses[0],name
  result.append(dict(model=name,first_loss=losses[0],last_loss=losses[-1],losses=losses,steps=a.steps,patient=sample['patient'],slice=sample['index'],crop=[y-32,y+32,x-32,x+32],valid=v.tolist(),diagnostic_compact_widths=True))
 write(out/'results.json',result)
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 for r in result:plt.plot(r['losses'],label=r['model'])
 plt.xlabel('Paso, misma muestra train');plt.ylabel('Pérdida enmascarada');plt.legend();plt.tight_layout();plt.savefig(out/'loss.png',dpi=300);plt.close();print(json.dumps([{k:v for k,v in r.items() if k!='losses'} for r in result],indent=2))
if __name__=='__main__':main()
