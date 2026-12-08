"""Generate small synthetic CT/RTSTRUCT only; no patient data are distributed."""
import copy,json
from pathlib import Path
import numpy as np,pydicom,yaml
from pydicom.dataset import FileDataset,FileMetaDataset
from pydicom.uid import CTImageStorage,ImplicitVRLittleEndian,generate_uid
from DICOM.core import build,IMPLEMENTATION_UID

def make_source(root):
    root=Path(root);source=root/'originals';source.mkdir(parents=True);truth={}
    for i in range(1,5):
        patient=f'S{i:03d}';folder=source/patient;folder.mkdir();study,series,frame=[generate_uid() for _ in range(3)];ct=[];u=np.array([1.,0,0]);v=np.array([0,.8,.6]) if i==3 else np.array([0,1.,0]);normal=np.cross(u,v);positions=[0,3,8,11,14] if i==4 else [0,3,6,9,12]
        hu=np.stack([np.indices((64,64))[0]*4+np.indices((64,64))[1]*2-500+z*10 for z in range(5)]).astype(np.float32)
        for z,pos in enumerate(positions):
            fm=FileMetaDataset();fm.TransferSyntaxUID=ImplicitVRLittleEndian;fm.MediaStorageSOPClassUID=CTImageStorage;fm.MediaStorageSOPInstanceUID=generate_uid();fm.ImplementationClassUID=IMPLEMENTATION_UID;d=FileDataset(None,{},file_meta=fm,preamble=b'\0'*128);d.SOPClassUID=CTImageStorage;d.SOPInstanceUID=fm.MediaStorageSOPInstanceUID;d.Modality='CT';d.StudyInstanceUID=study;d.SeriesInstanceUID=series;d.FrameOfReferenceUID=frame;d.PatientName='SYNTHETIC';d.PatientID=patient;d.Rows=64;d.Columns=64;d.PixelSpacing=[1,1];d.ImageOrientationPatient=list(u)+list(v);d.ImagePositionPatient=(np.array([10.,-20.,30.])+normal*pos).tolist();d.RescaleSlope=1;d.RescaleIntercept=-1000;d.RescaleType='HU';d.SamplesPerPixel=1;d.PhotometricInterpretation='MONOCHROME2';d.BitsAllocated=16;d.BitsStored=16;d.HighBit=15;d.PixelRepresentation=1;d.PixelData=(hu[z]+1000).astype(np.int16).tobytes();d.save_as(folder/f'CT_{z:03d}.dcm',enforce_file_format=True);ct.append(d)
        masks=np.zeros((6,5,64,64),np.uint8)
        for k,(r,c,size) in enumerate([(18,30,8),(34,30,6),(46,30,4),(30,12,8),(30,50,8),(12,30,4)]):masks[k,1:4,r:r+size,c:c+size]=1
        masks[1,2,36:38,32:34]=0
        rt=build(ct,masks)
        if i==1:rt.StructureSetROISequence[2].ROIName='BULO'
        if i==2:
            del rt.ROIContourSequence[5].ContourSequence;masks[5]=0
        roi=copy.deepcopy(rt.StructureSetROISequence[0]);roi.ROINumber=7;roi.ROIName='CTV';rt.StructureSetROISequence.append(roi);contour=copy.deepcopy(rt.ROIContourSequence[0]);contour.ReferencedROINumber=7;rt.ROIContourSequence.append(contour);obs=copy.deepcopy(rt.RTROIObservationsSequence[0]);obs.ObservationNumber=7;obs.ReferencedROINumber=7;rt.RTROIObservationsSequence.append(obs);rt.save_as(folder/'RTSTRUCT.dcm',enforce_file_format=True);truth[patient]=(hu,masks)
    splits=root/'splits.json';splits.write_text(json.dumps(dict(train=['S001','S002'],val=['S003'],test=['S004'])))
    config=root/'build.yaml';config.write_text(yaml.safe_dump(dict(version='synthetic1',run_id='synthetic',seed=42,split_fractions=[.5,.25,.25],context_slices=3,spacing_tolerance_mm=.05,plane_tolerance_mm=.1,selected_rois=['VEJIGA','RECTO','BULBO','FEMUR DER','FEMUR IZQ','VS'],C=6,exclude_selection_rois=['External','DUMMY'],max_neighbor_distance_mm=5.,geometry_recovery_policy='quarantine_pending_human_visual_review',ct_duplicate_policy='collapse_byte_identical',roi_mapping={'BULO':'BULBO'},patch_depth=3,patch_side=32)))
    return source,splits,config,truth
