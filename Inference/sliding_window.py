import torch

@torch.inference_mode()
def sliding_window(model,x,patch=(5,128,128),overlap=.5):
 if x.ndim!=5 or x.shape[0]!=1 or not 0<=overlap<1:raise ValueError('Expected one B,C,D,H,W volume and overlap in[0,1)')
 spatial=x.shape[2:];patch=tuple(min(s,p) for s,p in zip(spatial,patch));starts=[]
 for n,p in zip(spatial,patch):
  step=max(1,int(p*(1-overlap)));ss=list(range(0,n-p+1,step));starts.append(sorted(set(ss+[n-p])))
 prob=torch.zeros((1,6,*spatial),device=x.device);count=torch.zeros((1,1,*spatial),device=x.device)
 for z in starts[0]:
  for y in starts[1]:
   for xx in starts[2]:
    slices=(slice(z,z+patch[0]),slice(y,y+patch[1]),slice(xx,xx+patch[2]));p=model(x[(slice(None),slice(None),*slices)]).float().sigmoid();prob[(slice(None),slice(None),*slices)]+=p;count[(slice(None),slice(None),*slices)]+=1
 if (count==0).any():raise ValueError('Uncovered voxels')
 return prob/count,count>0

