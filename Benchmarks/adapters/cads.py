"""Actual CADS research553/556 with original preprocessing and inverse geometry."""
import json,importlib.util,shutil
import numpy as np
from Functions.common import ROOT,sha
from .common import setup,prepare,native_array

def module(base,file,name,runtime_root=None):
    manifest=json.loads((base/'download_manifest.json').read_text());path=base/'source'/file
    if sha(path)!=manifest['source_files'][file]['sha256']:raise ValueError('CADS pinned source checksum mismatch')
    # Upstream derives its temporary directory from __file__. Execute a verified
    # copy under this prediction's output so no runtime cache touches checkpoints.
    if runtime_root is not None:
        target=runtime_root/file;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():raise FileExistsError('CADS runtime source already exists')
        shutil.copy2(path,target)
        if sha(target)!=manifest['source_files'][file]['sha256']:raise ValueError('CADS runtime source checksum mismatch')
        path=target
    spec=importlib.util.spec_from_file_location(name,path);result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result

def infer(dicom_dir,out,device,series_uid=None):
    import torch
    base=ROOT/'checkpoints/external/cads';setup(base/'weights');hu,g,original,input_file=prepare(dicom_dir,out,series_uid)
    direction=np.column_stack([g['orientation'][:3],g['orientation'][3:],g['normal']])
    if not np.allclose(abs(direction),np.eye(3),atol=1e-5):raise ValueError('CADS oblique inverse restoration not validated')
    import nnunetv2.inference.predict_from_raw_data as predictor_module
    from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import nnUNetTrainerNoMirroring
    predictor_module.recursive_find_python_class=lambda folder,name,current_module:nnUNetTrainerNoMirroring if name=='nnUNetTrainerNoMirroring' else (_ for _ in ()).throw(ValueError('Unsupported CADS trainer'))
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    prep=module(base,'cads/dataset_utils/preprocessing.py','cads_preprocessing',runtime_root=out/'upstream_runtime');maps=module(base,'cads/dataset_utils/bodyparts_labelmaps.py','cads_labelmap',runtime_root=out/'upstream_runtime');tmp,prepared,metadata,changed=prep.preprocess_nifti(str(input_file),spacing=1.5,num_threads_preprocessing=2);mask=np.zeros((6,*hu.shape),np.uint8)
    for task,folder,mapping in [(553,'Dataset553_Totalseg253',{0:'urinary_bladder'}),(556,'Dataset556_GC256',{1:'rectum',5:'seminal_vesicle'})]:
        candidates=list((base/'weights'/folder).glob('nnUNetTrainerNoMirroring__*__3d_fullres'))
        if len(candidates)!=1:raise ValueError('Missing/ambiguous CADS pretrained model directory')
        predictor=predictor_module.nnUNetPredictor(tile_step_size=.5,use_gaussian=True,use_mirroring=False,device=torch.device(device),verbose=False,allow_tqdm=True);predictor.initialize_from_trained_model_folder(str(candidates[0]),'all','checkpoint_final.pth')
        image,props=SimpleITKIO().read_images([prepared]);target=out/f'preprocessed_{task}';predictor.predict_single_npy_array(image,props,None,str(target),False);native=out/f'native_{task}.nii.gz'
        if changed:prep.restore_seg_in_orig_format(str(target)+'.nii.gz',str(native),metadata,num_threads_preprocessing=2)
        else:__import__('shutil').copyfile(str(target)+'.nii.gz',native)
        a=native_array(native,original);inv=maps.map_taskid_to_labelmaps[task]
        for k,name in mapping.items():
            label=next(i for i,n in inv.items() if n==name)
            if predictor.dataset_json['labels'].get(name)!=label:raise ValueError('CADS checkpoint ontology mismatch')
            mask[k]=a==label
        del predictor
        if str(device).startswith('cuda'):torch.cuda.empty_cache()
    return mask,dict(supported=['VEJIGA','RECTO','VS'],geometry_native_verified=True,training=False,optional_morphological_postprocessing=False,weights_license='CC BY-NC-SA4.0 research',source_commit_verified=True)
