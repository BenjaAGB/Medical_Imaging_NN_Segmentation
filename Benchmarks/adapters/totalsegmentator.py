"""Actual TotalSegmentator pretrained bladder inference; no fitting/downloads."""
import os,importlib
import numpy as np
from Functions.common import ROOT,write
from .common import setup,prepare,native_array

def infer(dicom_dir,out,device,series_uid=None):
    base=ROOT/'checkpoints/external/totalsegmentator';setup(base/'weights');home=out/'package_config';home.mkdir();os.environ.update(TOTALSEG_HOME_DIR=str(home),TOTALSEG_WEIGHTS_PATH=str(base/'weights'));write(home/'config.json',dict(totalseg_id='local_research',prediction_counter=0,send_usage_stats=False,statistics_disclaimer_shown=True))
    hu,g,original,input_file=prepare(dicom_dir,out,series_uid)
    from totalsegmentator.python_api import totalsegmentator
    from totalsegmentator.map_to_binary import class_map
    import nnunetv2.inference.predict_from_raw_data as predictor_module
    importlib.import_module('totalsegmentator.nnunet')
    def exact_trainer(folder,name,module):
        for m in ['nnunetv2.training.nnUNetTrainer.nnUNetTrainer','nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs_NoMirroring','nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs','nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring','totalsegmentator.custom_trainers']:
            cls=getattr(importlib.import_module(m),name,None)
            if cls is not None:return cls
        raise ValueError('Published checkpoint trainer not supported')
    predictor_module.recursive_find_python_class=exact_trainer
    label=next(k for k,v in class_map['total'].items() if v=='urinary_bladder');package_device='gpu:'+device.split(':')[1] if device.startswith('cuda:') else 'cpu'
    image=totalsegmentator(input_file,output=None,ml=True,task='total',roi_subset=['urinary_bladder'],fast=False,preview=False,statistics=False,radiomics=False,quiet=False,nr_thr_resamp=2,nr_thr_saving=1,device=package_device,remove_small_blobs=False)
    import nibabel as nib
    file=out/'native_labels.nii.gz';nib.save(image,str(file));a=native_array(file,original);assert set(np.unique(a))<={0,label};mask=np.zeros((6,*hu.shape),np.uint8);mask[0]=a==label;return mask,dict(supported=['VEJIGA'],geometry_native_verified=True,training=False,telemetry=False,implicit_download=False)
