"""Published weights ONLY: explicit ontology, licenses and local availability."""
from Functions.common import ROOT
MODELS={
 'totalsegmentator':dict(supported=['VEJIGA'],weights=ROOT/'checkpoints/external/totalsegmentator/weights',package='totalsegmentator',weight_license='Apache-2.0 task total, upstream attribution retained',reference='https://github.com/wasserth/TotalSegmentator/releases/tag/v2.0.0-weights'),
 'cads':dict(supported=['VEJIGA','RECTO','VS'],weights=ROOT/'checkpoints/external/cads/weights',package='nnunetv2',weight_license='CC BY-NC-SA-4.0 research weights; source Apache-2.0',reference='https://github.com/murong-xu/CADS/releases/tag/cads-model-research_v1.0.0')}

def available(name):
    import importlib.util
    r=MODELS[name];return r['weights'].exists() and importlib.util.find_spec(r['package']) is not None
