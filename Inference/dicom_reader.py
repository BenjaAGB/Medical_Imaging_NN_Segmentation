"""CT-only DICOM ingestion and physical context. Never reads GT/RTSTRUCT contours."""
import json,warnings
from pathlib import Path
import numpy as np
import pydicom
from pydicom.uid import CTImageStorage
from Functions.dicom_geometry import validate_ct
from Functions.common import sha,repo_path

def ct_paths(dicom_dir=None,dataset_root=None,patient=None,series_uid=None):
    if dicom_dir:
        candidates=[]
        for p in sorted(Path(dicom_dir).rglob('*')):
            if not p.is_file():continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    meta=pydicom.filereader.read_file_meta_info(p)
                    # Exclude RTSTRUCT before reading its dataset.
                    if str(getattr(meta,'MediaStorageSOPClassUID',''))!=str(CTImageStorage):continue
                    d=pydicom.dcmread(p,stop_before_pixels=True,specific_tags=['SeriesInstanceUID'])
                candidates.append((p,str(d.SeriesInstanceUID)))
            except (pydicom.errors.InvalidDicomError,OSError,AttributeError):continue
        series={s for _,s in candidates}
        if series_uid: candidates=[(p,s) for p,s in candidates if s==series_uid]
        elif len(series)>1:raise ValueError('Multiple CT series found; provide --series-uid (never auto-select)')
        paths=[p for p,_ in candidates]
    else:
        if not dataset_root or not patient:raise ValueError('Provide --dicom-dir OR --dataset-root and --patient')
        root=Path(dataset_root);info=json.loads((root/'dataset_info.json').read_text());trace=json.loads((root/'patients'/patient/'source_private.json').read_text())
        # Only CT entries are inspected; RTSTRUCT name/hash/ROI fields are unused.
        source=repo_path(info['input'])/trace['source_folder'];paths=[]
        for item in trace['ct_files']:
            p=source/item['file']
            if sha(p)!=item['sha256']:raise ValueError('Source CT checksum mismatch')
            paths.append(p)
    if not paths:raise ValueError('No supported single-frame CTImageStorage files found')
    return paths

def read_ct(**kwargs):
    records=[]
    for p in ct_paths(**kwargs):
        with warnings.catch_warnings():warnings.simplefilter('ignore');d=pydicom.dcmread(p)
        if str(d.SOPClassUID)!=str(CTImageStorage) or getattr(d,'NumberOfFrames',1)!=1:raise ValueError('Only conventional single-frame CT is verified')
        if not hasattr(d,'RescaleSlope') or not hasattr(d,'RescaleIntercept'):raise ValueError('HU rescale fields required')
        slope=float(d.RescaleSlope);intercept=float(d.RescaleIntercept)
        if not np.isfinite([slope,intercept]).all() or slope==0:raise ValueError('Invalid HU rescale')
        records.append((p,d))
    first=records[0][1];n=np.cross(np.array(first.ImageOrientationPatient[:3],float),np.array(first.ImageOrientationPatient[3:],float))
    records.sort(key=lambda x:float(np.dot(x[1].ImagePositionPatient,n)));headers=[d for _,d in records];pos=validate_ct(headers)
    hu=np.stack([d.pixel_array.astype(np.float32)*float(d.RescaleSlope)+float(d.RescaleIntercept) for d in headers]).astype(np.float32)
    if not np.isfinite(hu).all():raise ValueError('Nonfinite HU')
    for d in headers:
        if str(getattr(d,'RescaleType','HU')).upper() not in ['HU','']:raise ValueError('Unsupported CT rescale units; HU required')
    g=dict(shape=list(hu.shape),positions_mm=(pos-pos[0]).tolist(),pixel_spacing_mm=list(map(float,headers[0].PixelSpacing)),orientation=list(map(float,headers[0].ImageOrientationPatient)),normal=n.tolist(),origin_lps_mm=list(map(float,headers[0].ImagePositionPatient)),valid_context_edges=(np.diff(pos)<=5+1e-6).tolist())
    private=dict(files=[dict(path=str(p.resolve()),sha256=sha(p),SOPInstanceUID=str(d.SOPInstanceUID)) for p,d in records],StudyInstanceUID=str(headers[0].StudyInstanceUID),SeriesInstanceUID=str(headers[0].SeriesInstanceUID),FrameOfReferenceUID=str(headers[0].FrameOfReferenceUID))
    return hu,headers,g,private

def context(geometry,maximum=5.,policy='strict'):
    p=np.asarray(geometry['positions_mm']);strict={};edges={};status=['not_inferred_missing_context']*len(p)
    for z,t in enumerate(p):
        chosen=[]
        for sign in [-1,1]:
            candidates=np.flatnonzero((sign*(p-t)>1e-6)&(sign*(p-t)<=maximum+1e-6))
            if not len(candidates):chosen.append(None);continue
            dist=np.abs(p[candidates]-t);ii=candidates[np.isclose(dist,dist.min(),atol=1e-6,rtol=0)]
            if len(ii)!=1:raise ValueError('Ambiguous equidistant CT context')
            i=int(ii[0]);lo,hi=sorted([i,z])
            chosen.append(i if all(geometry['valid_context_edges'][lo:hi]) else None)
        left,right=chosen
        if left is not None and right is not None:strict[z]=[left,z,right];status[z]='inferred_real_bilateral_context'
        elif policy=='replicate_nearest' and ((z==0 and right is not None) or (z==len(p)-1 and left is not None)):
            edges[z]=[z,z,right] if z==0 else [left,z,z];status[z]='inferred_EXPERIMENTAL_replicated_central_context'
    return strict,edges,status
