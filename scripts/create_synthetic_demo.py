"""Generate a no-PHI demo, independent of clinical sources."""
import argparse
from Functions.common import repo_path
from tests.fixtures_factory import make_source

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='outputs/synthetic_demo');a=p.parse_args();root=repo_path(a.output)
    if root.exists():raise FileExistsError(root)
    source,splits,config,_=make_source(root);print('Synthetic source, splits and build config created under',a.output)
if __name__=='__main__':main()
