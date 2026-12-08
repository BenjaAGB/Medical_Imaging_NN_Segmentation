"""Synthetic end-to-end and training-only interface acceptance."""
import json,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np,pytest,torch
from Functions.common import ROOT

def test_main_is_training_only():
    result=subprocess.run([sys.executable,str(ROOT/'main.py'),'--help'],capture_output=True,text=True);assert result.returncode==0
    assert 'export-rtstruct' not in result.stdout and 'evaluate' not in result.stdout and '--model' in result.stdout
    for bad in ['evaluate','infer','dataset','export-rtstruct','benchmark']:
        result=subprocess.run([sys.executable,str(ROOT/'main.py'),bad],capture_output=True);assert result.returncode==2

@pytest.fixture(scope='module')
def generated(tmp_path_factory):
    from tests.fixtures_factory import make_source
    from Dataset_Generation.build_dataset import build
    from Dataset_Generation.validate_dataset import validate
    tmp=tmp_path_factory.mktemp('synthetic_repository');source,splits,config,truth=make_source(tmp);out=tmp/'processed';info=build(source,out,config,splits_file=splits);result=validate(out,source);assert result['status']=='passed';return tmp,out,source,truth

def test_regenerated_synthetic_all_modalities(generated):
    tmp,out,source,truth=generated;info=json.loads((out/'dataset_info.json').read_text());assert info['processed_patients']==4 and info['samples_2d']==12 and info['samples_2_5d']==12;assert info['modality_3d']['eligible_volumes']==3
    for p,(hu,mask) in truth.items():
        np.testing.assert_array_equal(np.load(out/'patients'/p/'ct.npy'),hu);np.testing.assert_array_equal(np.load(out/'patients'/p/'masks.npy'),mask)
    m=json.loads((out/'patients/S002/metadata.json').read_text());assert not np.array(m['slice_loss_valid'])[:,5].any()
    from Training.paired_data import PairedDataset
    ds=PairedDataset(out,'test','2_5d',preprocessing={'mode':'2_5d','preprocess':'multi_window'});assert len(ds)==3 and ds[0]['image'].shape==(6,64,64)

def test_train_smoke_resume_evaluate(generated):
    from Training.engine import train
    from Functions.config import DEFAULT
    from Evaluation.evaluate_core import evaluate
    tmp,out,source,_=generated;c=DEFAULT|dict(model='unet5_control',base_channels=2,max_channels=16,mode='2_5d',sampler='natural',epochs=1,batch_size=1,steps_per_epoch=1,validation_batches=1,num_workers=0,precision='fp32',amp=False,patience=0,dataset_root=str(out));run=tmp/'run';train(c,out,run);first=torch.load(run/'training_state.pth',weights_only=False);assert first['global_step']==1;train(c|{'epochs':2},out,run,resume=run/'training_state.pth');assert torch.load(run/'training_state.pth',weights_only=False)['global_step']==2
    result=evaluate(c|{'validation_batches':None},run/'best.pth',out,tmp/'evaluation','val');assert result['samples']==3

def test_all_models_modes_forward_backward_and_sliding():
    from Functions.config import DEFAULT,create_model,channels
    from Inference.core import predict_arrays
    torch.set_num_threads(2)
    for model in ['unet5_control','pelvinext_conv_only','pelvinext_bottleneck_attention']:
        for mode in ['2d','2_5d','3d']:
            c=DEFAULT|dict(model=model,mode=mode,base_channels=2,max_channels=16,pelvi_depth=2,blocks=1,patch_voxels=[3,32,32]);m=create_model(c);shape=(1,channels(c),3,64,64) if mode=='3d' else (1,channels(c),64,64);z=m(torch.zeros(shape));z.square().mean().backward();assert torch.isfinite(z).all();assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
            if mode=='3d':
                m.eval();a,status,_=predict_arrays(m,c,np.zeros((3,64,64),np.float32),dict(positions_mm=[0,3,6],valid_context_edges=[True,True]));assert a.shape==(6,3,64,64) and np.isfinite(a).all()

def test_native_3d_loader_and_voxel_unknown(generated):
    from Training.datasets import VolumePatches
    from Functions.config import DEFAULT
    _,out,_,_=generated;c=DEFAULT|dict(mode='3d',sampler='natural',batch_size=1,patch_voxels=[3,32,32]);source=VolumePatches(c,out,'train');x,y,v=source.source.patch('S002',2,30,30);assert x.shape==(2,3,32,32) and y.shape==v.shape==(6,3,32,32);assert not v[5].any()
    with pytest.raises(ValueError,match='eligible'):VolumePatches(c,out,'test')

def test_no_GT_in_DICOM_reader_and_roundtrip(generated):
    from Inference.dicom_reader import read_ct
    from DICOM.core import build,verify_file
    import pydicom
    tmp,out,source,truth=generated;original=pydicom.dcmread
    def guard(path,*args,**kwargs):
        if str(path).endswith('RTSTRUCT.dcm'):raise AssertionError('RTSTRUCT read during CT inference')
        return original(path,*args,**kwargs)
    with patch('pydicom.dcmread',side_effect=guard):hu,ct,g,_=read_ct(dicom_dir=source/'S003')
    rt=build(ct,truth['S003'][1]);file=tmp/'roundtrip.dcm';rt.save_as(file,enforce_file_format=True);result=verify_file(file,ct,truth['S003'][1]);assert result['different_pixels']==0 and result['all_output_UIDs_valid']

def test_masked_loss_and_synced_augmentation():
    from Functions.losses import masked_loss
    from Functions.config import DEFAULT
    from Functions.augmentation import rotate_joint
    z=torch.randn(1,6,16,16,requires_grad=True);y=torch.zeros_like(z);v=torch.ones(1,6,dtype=torch.bool);v[:,2]=False;a=masked_loss(z,y,v,DEFAULT);y[:,2]=1;assert torch.equal(a,masked_loss(z,y,v,DEFAULT));a.backward();assert not z.grad[:,2].any()
    x=torch.zeros(1,6,32,32);x[:,:,8:16,9:17]=1;target=x.clone();a,b,f=rotate_joint(x,target,[0.]);assert torch.equal(a,x) and torch.equal(b,target) and f.all()

def test_baseline_weights_hash_when_private_assets_present():
    from Functions.common import sha
    p=ROOT/'checkpoints/baseline/best.pth'
    if not p.exists():pytest.skip('Private baseline not provisioned; never distribute weights without authorization')
    assert sha(p)=='90bc89d60b4dc253d3c467aba15e446b70892db5e8463170adcd94136d140d6f'
