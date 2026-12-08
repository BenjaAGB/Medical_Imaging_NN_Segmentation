"""Publication, CT transforms, voxel validity and explicit error-color contracts."""
import numpy as np,pytest,torch
from Functions.config import DEFAULT
torch.set_num_threads(2)

@pytest.mark.parametrize('name',['multi_window','current_soft_window','wide_hu_window','nnunet_ct_style','own_ct_multiwindow'])
def test_hu_immutable_and_slice_major(name):
 from Functions.normalization import transform_hu
 hu=np.array([[[-1000,0,1000]],[[-500,100,1500]],[[-200,200,2000]]],np.float32);copy=hu.copy();c=DEFAULT|dict(preprocess=name,ct_statistics=dict(split='train',std=300,mean=100,percentile_00_5=-600,percentile_99_5=1500),window_ct_statistics=dict(split='train',windows=[dict(p005=-600,p995=1500,mean=100,std=300)]*2));out=transform_hu(hu,c);assert np.array_equal(hu,copy) and np.isfinite(out).all();assert out.shape[0]==(6 if 'multiwindow' in name or name=='multi_window' else 3)
 if name=='multi_window':np.testing.assert_array_equal(out[:2],transform_hu(hu[:1],c))

@pytest.mark.parametrize('kind',['rotation','translation','scale'])
def test_volume_aug_keeps_unknown_voxels_unknown_and_planes_synced(kind):
 from Training.datasets import augment_volume
 c=DEFAULT|dict(mode='3d',augmentation=kind,augmentation_probability=1.0,rotation_degrees=5,seed=42);x=torch.zeros(1,2,3,32,32);x[:,:,:,10:20,10:20]=1;y=torch.zeros(1,6,3,32,32);y[:,:,:,10:20,10:20]=1;v=torch.ones_like(y,dtype=torch.bool);v[:,2]=False;a,b,w,trace=augment_volume(x,y,v,c,1,0);assert not w[:,2].any();assert set(b.unique().tolist())<={0.,1.};assert torch.equal(a[:,:,0],a[:,:,1]) and torch.equal(b[:,:,0],b[:,:,1]);assert trace[0]['applied']

def test_error_map_tp_explicit():
 from Functions.visualization import confusion_rgba
 gt=np.array([[1,0],[1,0]],bool);pr=np.array([[1,1],[0,0]],bool);rgba,_=confusion_rgba(gt,pr,True);np.testing.assert_array_equal(rgba[0,0,:3],[1,0,1]);np.testing.assert_array_equal(rgba[0,1,:3],[1,0,0]);np.testing.assert_array_equal(rgba[1,0,:3],[0,0,1]);assert rgba[1,1,3]==0
 rgba,counts=confusion_rgba(gt,pr,False);assert not counts['evaluable'] and counts['TP'] is None;assert np.all(rgba[...,:3]==.5)

def test_public_scan_excludes_private_assets():
 from scripts.check_github_safety import check,candidates
 from Functions.common import ROOT
 result=check();assert result['status']=='PASSED',result
 assert all(p.relative_to(ROOT).as_posix() in ['Data/README.md','checkpoints/README.md'] or p.relative_to(ROOT).parts[0] not in {'Data','checkpoints','outputs','reports'} for p in candidates())

def test_outputs_cannot_mutate_datasets_or_weights():
 from Functions.common import reject_output
 for path in ['Data/Originales/new','Data/Procesados/new','Data/manifests/new','checkpoints/new']:
  with pytest.raises(ValueError,match='protected'):reject_output(path)

def test_statistics_from_validation_rejected_before_execution():
 from Functions.config import validate
 c=DEFAULT|dict(preprocess='nnunet_ct_style',ct_statistics=dict(split='val',std=1,mean=0,percentile_00_5=-1000,percentile_99_5=2000))
 with pytest.raises(ValueError,match='train'):validate(c)
