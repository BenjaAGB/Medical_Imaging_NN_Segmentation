"""Evaluate owned checkpoints on exactly the same processed samples."""
import argparse,json
from types import SimpleNamespace
import yaml
from Functions.common import repo_path,write,csvout,reject_output
from Functions.config import resolve
from Functions.resources import guard_device
from .evaluate_core import evaluate

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');p.add_argument('--limit-samples',type=int);a=p.parse_args();cfg=yaml.safe_load(repo_path(a.config).read_text());out=reject_output(a.output);guard_device(a.device);summaries=[]
    if cfg.get('split','val')=='test':raise ValueError('Comparison selection is validation-only; frozen test evaluation uses Evaluation.evaluate')
    for entry in cfg['models']:
        args=SimpleNamespace(routine='evaluate',checkpoint=repo_path(entry['checkpoint']),device=a.device,limit_samples=a.limit_samples);c,w=resolve(args);r=evaluate(c,w,repo_path(cfg.get('dataset_root',c['dataset_root'])),out/entry['name'],'val');summaries.append(dict(model=entry['name'],**r))
    if len({r['samples'] for r in summaries})!=1:raise ValueError('Comparison footprints differ')
    csvout(out/'comparison.csv',summaries);write(out/'comparison.json',dict(results=summaries,split='val',test_used=False));print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
