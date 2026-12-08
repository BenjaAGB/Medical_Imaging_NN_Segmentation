"""Local CT images and exact native-grid checks, no GT or external uploads."""
import os,json
import numpy as np
from Functions.common import ROOT,write
from Inference.dicom_reader import read_ct

def physical_image(hu,g):
    import SimpleITK as sitk
    d=np.diff(g['positions_mm'])
    if not len(d) or np.ptp(d)>.05:raise ValueError('External adapters require a regular native lattice')
    image=sitk.GetImageFromArray(hu);image.SetOrigin(g['origin_lps_mm']);image.SetSpacing([g['pixel_spacing_mm'][1],g['pixel_spacing_mm'][0],float(np.median(d))]);image.SetDirection(np.column_stack([g['orientation'][:3],g['orientation'][3:],g['normal']]).ravel().tolist());return image

def setup(weights):
    os.environ.update(nnUNet_raw=str(weights),nnUNet_preprocessed=str(weights),nnUNet_results=str(weights),nnUNet_compile='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    # No telemetry or patient upload, and no implicit weight download.
    import requests
    def offline(self,method,url,*args,**kwargs):raise RuntimeError('Offline adapter: network request blocked; provision published weights explicitly')
    requests.sessions.Session.request=offline

def prepare(dicom_dir,out,series_uid=None):
    import SimpleITK as sitk
    hu,ct,g,private=read_ct(dicom_dir=dicom_dir,series_uid=series_uid);original=physical_image(hu,g);input_file=out/'input_CT.nii.gz';sitk.WriteImage(original,str(input_file));write(out/'geometry.json',g);write(out/'source_ct_private.json',private);return hu,g,original,input_file

def native_array(path,original):
    import SimpleITK as sitk
    image=sitk.ReadImage(str(path))
    for method in ['GetOrigin','GetSpacing','GetDirection']:
        if not np.allclose(getattr(image,method)(),getattr(original,method)(),atol=1e-4):raise ValueError('External prediction native geometry mismatch')
    a=sitk.GetArrayFromImage(image)
    if a.shape!=sitk.GetArrayFromImage(original).shape:raise ValueError('External prediction native shape mismatch')
    return a
