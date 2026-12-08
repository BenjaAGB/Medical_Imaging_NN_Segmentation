"""Six-ROI research RTSTRUCT from CT references, without an expert template."""
import datetime,json,warnings
from pathlib import Path
import numpy as np
import pydicom
from pydicom.dataset import Dataset,FileDataset,FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import UID,generate_uid,RTStructureSetStorage,ImplicitVRLittleEndian
from scipy.ndimage import binary_fill_holes
from DICOM.contours import contours_from_mask
from DICOM.rasterize import reconstruct
from Functions.dicom_geometry import validate_ct
from Functions.common import ROIS,sha,write,repo_path

# Stable implementation identity for this software; never inherited from a CT vendor.
IMPLEMENTATION_UID='2.25.159826667737957872493857513021712966687'

def build(ct,masks,partial=False,experimental=False):
    validate_ct(ct)
    if masks.shape!=(6,len(ct),int(ct[0].Rows),int(ct[0].Columns)) or not np.isin(masks,[0,1]).all():raise ValueError('Invalid binary prediction shape')
    for d in ct:
        if not all(UID(str(getattr(d,k))).is_valid for k in ['StudyInstanceUID','SeriesInstanceUID','FrameOfReferenceUID','SOPInstanceUID','SOPClassUID']):raise ValueError('Nonconformant source CT reference UID; refuse silent source repair')
    fm=FileMetaDataset();fm.FileMetaInformationVersion=b'\x00\x01';fm.TransferSyntaxUID=ImplicitVRLittleEndian;fm.MediaStorageSOPClassUID=RTStructureSetStorage;fm.MediaStorageSOPInstanceUID=generate_uid();fm.ImplementationClassUID=IMPLEMENTATION_UID;fm.ImplementationVersionName='MI_CLI_1_0'
    rt=FileDataset(None,{},file_meta=fm,preamble=b'\0'*128);rt.SOPClassUID=RTStructureSetStorage;rt.SOPInstanceUID=fm.MediaStorageSOPInstanceUID;rt.SeriesInstanceUID=generate_uid();rt.StudyInstanceUID=ct[0].StudyInstanceUID;rt.FrameOfReferenceUID=ct[0].FrameOfReferenceUID;rt.Modality='RTSTRUCT';rt.SeriesNumber='999';rt.InstanceNumber='1'
    rt.PatientName='RESEARCH';rt.PatientID='RESEARCH';rt.PatientBirthDate='';rt.PatientSex='';rt.StudyDate='';rt.StudyTime='';rt.StudyID='';rt.AccessionNumber='';rt.ReferringPhysicianName='';rt.OperatorsName='';rt.PositionReferenceIndicator='';rt.Manufacturer='MedicalImagingResearch';rt.SoftwareVersions='MI_CLI_1_0'
    now=datetime.datetime.now(datetime.timezone.utc);rt.StructureSetDate=now.strftime('%Y%m%d');rt.StructureSetTime=now.strftime('%H%M%S');rt.InstanceCreationDate=rt.StructureSetDate;rt.InstanceCreationTime=rt.StructureSetTime
    rt.StructureSetLabel='AI_PARTIAL' if partial else 'AI_EXPERIMENT' if experimental else 'AI_RESEARCH';rt.StructureSetName='Six ROI predictions';rt.StructureSetDescription=('PARTIAL COVERAGE. ' if partial else 'EXPERIMENTAL EDGE CONTEXT. ' if experimental else '')+'Six AI ROI only. Research; not clinically validated. Refer to coverage manifest.';rt.ApprovalStatus='UNAPPROVED'
    frame=Dataset();frame.FrameOfReferenceUID=ct[0].FrameOfReferenceUID;study=Dataset();study.ReferencedSOPClassUID='1.2.840.10008.3.1.2.3.1';study.ReferencedSOPInstanceUID=ct[0].StudyInstanceUID;series=Dataset();series.SeriesInstanceUID=ct[0].SeriesInstanceUID;series.ContourImageSequence=Sequence([])
    for d in ct:
        ref=Dataset();ref.ReferencedSOPClassUID=d.SOPClassUID;ref.ReferencedSOPInstanceUID=d.SOPInstanceUID;series.ContourImageSequence.append(ref)
    study.RTReferencedSeriesSequence=Sequence([series]);frame.RTReferencedStudySequence=Sequence([study]);rt.ReferencedFrameOfReferenceSequence=Sequence([frame]);rt.StructureSetROISequence=Sequence([]);rt.ROIContourSequence=Sequence([]);rt.RTROIObservationsSequence=Sequence([])
    colors=[[0,200,255],[0,255,0],[255,100,0],[255,0,100],[150,0,255],[255,230,0]]
    for k,name in enumerate(ROIS):
        roi=Dataset();roi.ROINumber=k+1;roi.ROIName=name;roi.ReferencedFrameOfReferenceUID=ct[0].FrameOfReferenceUID;roi.ROIGenerationAlgorithm='AUTOMATIC';roi.ROIGenerationDescription='Own PyTorch model; research only';rt.StructureSetROISequence.append(roi)
        group=Dataset();group.ReferencedROINumber=k+1;group.ROIDisplayColor=colors[k];holes=any(np.any(binary_fill_holes(plane)!=plane) for plane in masks[k]);kind='CLOSEDPLANAR_XOR' if holes else 'CLOSED_PLANAR';contours=contours_from_mask(masks[k],ct,kind)
        if contours:group.ContourSequence=Sequence(contours)
        rt.ROIContourSequence.append(group)
        observation=Dataset();observation.ObservationNumber=k+1;observation.ReferencedROINumber=k+1;observation.RTROIInterpretedType='ORGAN';observation.ROIInterpreter='';observation.ROIObservationDescription='AI prediction; no expert contour copied';rt.RTROIObservationsSequence.append(observation)
    return rt

def verify_file(path,ct,masks):
    rt=pydicom.dcmread(path);recovered,info=reconstruct(rt,ct)
    if not np.array_equal(recovered,masks):raise ValueError('RTSTRUCT independent roundtrip mismatch')
    assert [str(r.ROIName) for r in rt.StructureSetROISequence]==ROIS
    for e in list(rt.iterall())+list(rt.file_meta):
        if e.VR=='UI':
            values=e.value if isinstance(e.value,pydicom.multival.MultiValue) else [e.value]
            if any(not UID(str(v)).is_valid for v in values):raise ValueError('Nonconformant output UID')
    frame=rt.ReferencedFrameOfReferenceSequence[0];study=frame.RTReferencedStudySequence[0];series=study.RTReferencedSeriesSequence[0]
    assert str(frame.FrameOfReferenceUID)==str(ct[0].FrameOfReferenceUID) and str(study.ReferencedSOPInstanceUID)==str(ct[0].StudyInstanceUID) and str(series.SeriesInstanceUID)==str(ct[0].SeriesInstanceUID)
    assert [str(r.ReferencedSOPInstanceUID) for r in series.ContourImageSequence]==[str(d.SOPInstanceUID) for d in ct]
    return dict(pixel_exact=True,different_pixels=0,ROI_names=ROIS,all_output_UIDs_valid=True,ImplementationClassUID_replaced=True,CT_references_exact=True,clinical_validation=False,TPS_acceptance=False,**info)

def export(prediction_dir,output,allow_partial=False,template=None):
    source=Path(prediction_dir);out=Path(output)
    if out.exists():raise FileExistsError('RTSTRUCT output exists')
    info=json.loads((source/'inference.json').read_text());private=json.loads((source/'source_ct_private.json').read_text());pred=np.load(source/'predicted_masks.npy',mmap_mode='r');indices=info['inferred_indices'];partial=bool(info['not_inferred_indices'])
    if partial and not allow_partial:raise ValueError('Incomplete coverage: full export withheld. Explicit --allow-partial exports only declared inferred planes')
    if not indices:raise ValueError('No inferred CT planes to export')
    headers=[]
    for i in indices:
        r=private['files'][i]
        if sha(r['path'])!=r['sha256']:raise ValueError('Source CT changed')
        with warnings.catch_warnings():warnings.simplefilter('ignore');d=pydicom.dcmread(repo_path(r['path']),stop_before_pixels=True)
        if str(d.SOPInstanceUID)!=r['SOPInstanceUID']:raise ValueError('CT order/identity mismatch')
        headers.append(d)
    template_note=None
    if template:
        with warnings.catch_warnings():warnings.simplefilter('ignore');t=pydicom.dcmread(template,stop_before_pixels=True)
        if t.Modality!='RTSTRUCT' or str(t.StudyInstanceUID)!=str(headers[0].StudyInstanceUID):raise ValueError('Incompatible RTSTRUCT template')
        frames=[str(f.FrameOfReferenceUID) for f in getattr(t,'ReferencedFrameOfReferenceSequence',[])]
        if str(headers[0].FrameOfReferenceUID) not in frames:raise ValueError('Template FrameOfReferenceUID does not match CT')
        template_note=dict(sha256=sha(template),usage='identity compatibility only; expert contours and inherited file meta NOT copied')
    masks=np.asarray(pred[:,indices]);rt=build(headers,masks,partial,info['edge_policy']!='strict');out.mkdir(parents=True,mode=0o700);file=out/'AI_RESEARCH_RTSTRUCT.dcm';rt.save_as(file,enforce_file_format=True);file.chmod(0o600)
    result=verify_file(file,headers,masks);result.update(partial=partial,edge_policy=info['edge_policy'],inferred_indices=indices,not_inferred_indices=info['not_inferred_indices'],checkpoint_sha256=info['checkpoint_sha256'],export_sha256=sha(file),expert_contours_copied=False,template=template_note,privacy='patient name/ID replaced by RESEARCH; reference UIDs remain linkable. Local private research artifact, not fully anonymized or authorized for sharing')
    result.update(source_prediction_directory=str(source.resolve()),source_inference_sha256=sha(source/'inference.json'),native_geometry=json.loads((source/'geometry.json').read_text()),exported_mask_shape=list(masks.shape),source_StudyInstanceUID=str(headers[0].StudyInstanceUID),source_SeriesInstanceUID=str(headers[0].SeriesInstanceUID),source_FrameOfReferenceUID=str(headers[0].FrameOfReferenceUID),exported_CT_SOPInstanceUIDs=[str(d.SOPInstanceUID) for d in headers],warnings=(['Partial coverage: omitted CT planes remain uninferred, never verified background'] if partial else [])+(['Experimental edge policy; clinical validity not established'] if info['edge_policy']!='strict' else [])+['TPS acceptance and clinical review pending'])
    write(out/'roundtrip.json',result);(out/'roundtrip.json').chmod(0o600)
    return dict(output=str(out.resolve()),pixel_exact=True,partial=partial,experimental=info['edge_policy']!='strict',all_UIDs_valid=True)
