"""Fixed batch/step controls: natural7+negative1 vs natural4+stratified3+negative1."""
import json
from pathlib import Path
import torch
from Functions.augmentation import RandomAxialRotation
from Functions.affine import SamplingIntervention,generator


class MixedSampler:
    def __init__(self,c,root,out):
        if c['mode']!='2d':raise ValueError('This sampling ablation supports2D only; use natural for2.5D')
        self.c=c;self.trace=Path(out)/'sampling_actual.jsonl'
        self.source=SamplingIntervention(c|{'sampling_intervention':'stratified'},root,self.trace)

    @torch.no_grad()
    def __call__(self,x,y,v,patients,indices,epoch):
        n=len(x);nneg=min(n-1,max(1,round(n*.125))) if n>=2 else 0
        nstrat=min(n-nneg-1,max(1,round(n*.375))) if self.c['sampler']=='mixed' and n>=3 else 0;nnat=n-nneg-nstrat
        key=json.dumps(list(zip(patients,map(int,indices))))
        neg_rng=generator(self.c['seed'],epoch,'negative|'+key);strat_rng=generator(self.c['seed'],epoch,'stratified|'+key)
        selected=[];record=[]
        for _ in range(nstrat):
            k=self.source.choose(list(range(6)),strat_rng);p=self.source.choose(sorted(self.source.pool[k]),strat_rng);i=self.source.choose(self.source.pool[k][p],strat_rng);s=self.source.ds[i]
            assert s['valid'][k] and s['target'][k].any();selected.append(s);record.append({'patient':s['patient'],'index':s['index'],'role':'stratified','roi':k})
        for _ in range(nneg):
            p=self.source.choose(sorted(self.source.negatives),neg_rng);i=self.source.choose(self.source.negatives[p],neg_rng);s=self.source.ds[i]
            assert s['valid'].all() and not s['target'].any();selected.append(s);record.append({'patient':s['patient'],'index':s['index'],'role':'verified_negative','roi':None})
        if selected:
            x=torch.cat([x[:nnat],torch.stack([s['image'] for s in selected]).to(x.device)])
            y=torch.cat([y[:nnat],torch.stack([s['target'] for s in selected]).to(y.device)])
            v=torch.cat([v[:nnat],torch.stack([s['valid'] for s in selected]).to(v.device)])
        assert len(x)==n
        with self.trace.open('a') as f:f.write(json.dumps({'epoch':int(epoch),'batch_size':n,'natural':nnat,'stratified':nstrat,'negative':nneg,'source_slots':list(zip(patients,map(int,indices))),'draws':record})+'\n')
        return x,y,v,None,[]


def transform(c,root,out):
    if c.get('sampler','natural')=='natural':return RandomAxialRotation(c|{'augmentation':'none'})
    if c['sampler'] not in ['natural_negative','mixed']:raise ValueError('Unknown sampler')
    return MixedSampler(c,root,out)
