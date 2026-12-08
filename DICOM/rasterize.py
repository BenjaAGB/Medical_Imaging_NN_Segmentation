import numpy as np
from pydicom.uid import RTStructureSetStorage
from matplotlib.path import Path as PolygonPath
from Functions.common import ROIS
from Functions.dicom_geometry import validate_ct

def reconstruct(rt,ct,roi_names=ROIS):
    validate_ct(ct)
    if rt.Modality!='RTSTRUCT' or str(rt.SOPClassUID)!=str(RTStructureSetStorage):raise ValueError('Wrong DICOM type')
    if str(rt.file_meta.MediaStorageSOPInstanceUID)!=str(rt.SOPInstanceUID) or str(rt.file_meta.MediaStorageSOPClassUID)!=str(rt.SOPClassUID):raise ValueError('File meta identity mismatch')
    defs={int(r.ROINumber):r for r in rt.StructureSetROISequence}
    if len(defs)!=len(rt.StructureSetROISequence):raise ValueError('Duplicate ROI number')
    obs=[int(o.ObservationNumber) for o in rt.RTROIObservationsSequence]
    if len(obs)!=len(set(obs)):raise ValueError('Duplicate observation number')
    for sequence in [rt.ROIContourSequence,rt.RTROIObservationsSequence]:
        if any(int(r.ReferencedROINumber) not in defs for r in sequence):raise ValueError('Unknown referenced ROI number')
    by_uid={str(d.SOPInstanceUID):z for z,d in enumerate(ct)};shape=(len(ct),int(ct[0].Rows),int(ct[0].Columns));masks=np.zeros((len(roi_names),*shape),bool);contours=0;missing_original=0
    seen=set()
    for roi in rt.ROIContourSequence:
        number=int(roi.ReferencedROINumber);name=str(defs[number].ROIName)
        if name not in roi_names:
            missing_original+=sum(str(ref.ReferencedSOPInstanceUID) not in by_uid for c in getattr(roi,'ContourSequence',[]) for ref in getattr(c,'ContourImageSequence',[]));continue
        if number in seen:raise ValueError('Duplicate target contour group')
        seen.add(number);k=roi_names.index(name);types={str(c.ContourGeometricType) for c in getattr(roi,'ContourSequence',[])}
        if not types<={'CLOSED_PLANAR','CLOSEDPLANAR_XOR'} or len(types)>1:raise ValueError('Mixed or unsupported contour types')
        if str(defs[number].ReferencedFrameOfReferenceUID)!=str(ct[0].FrameOfReferenceUID):raise ValueError('ROI frame mismatch')
        for c in getattr(roi,'ContourSequence',[]):
            if len(c.ContourImageSequence)!=1:raise ValueError('Ambiguous CT reference')
            ref=c.ContourImageSequence[0];uid=str(ref.ReferencedSOPInstanceUID)
            if uid not in by_uid:raise ValueError('Prediction CT reference missing')
            z=by_uid[uid];ds=ct[z]
            if str(ref.ReferencedSOPClassUID)!=str(ds.SOPClassUID):raise ValueError('CT SOP class mismatch')
            xyz=np.asarray(c.ContourData,float).reshape(-1,3)
            if len(xyz)!=int(c.NumberOfContourPoints) or len(xyz)<3 or not np.isfinite(xyz).all():raise ValueError('Contour data invalid')
            iop=np.asarray(ds.ImageOrientationPatient,float);u=iop[:3];v=iop[3:];n=np.cross(u,v)
            basis=np.column_stack([u*float(ds.PixelSpacing[1]),v*float(ds.PixelSpacing[0]),n])
            local=np.linalg.solve(basis,(xyz-np.asarray(ds.ImagePositionPatient,float)).T).T
            if np.max(abs(local[:,2]))>1e-4:raise ValueError('Prediction contour outside CT plane')
            xy=local[:,:2];h,w=shape[1:]
            if xy[:,0].min()<-.5001 or xy[:,1].min()<-.5001 or xy[:,0].max()>w-.4999 or xy[:,1].max()>h-.4999:raise ValueError('Contour outside pixel footprint')
            xmin=max(0,int(np.floor(xy[:,0].min())));xmax=min(w-1,int(np.ceil(xy[:,0].max())))
            ymin=max(0,int(np.floor(xy[:,1].min())));ymax=min(h-1,int(np.ceil(xy[:,1].max())))
            yy,xx=np.mgrid[ymin:ymax+1,xmin:xmax+1];points=np.column_stack([xx.ravel(),yy.ravel()])
            # Matplotlib polygon containment, independent of marching squares and skimage polygon fill.
            polygon=PolygonPath(np.vstack([xy,xy[0]]),closed=True)
            region=polygon.contains_points(points).reshape(yy.shape);dest=masks[k,z,ymin:ymax+1,xmin:xmax+1]
            if str(c.ContourGeometricType)=='CLOSEDPLANAR_XOR':dest^=region
            else:dest|=region
            contours+=1
    return masks,{'prediction_contours':contours,'preserved_non_target_missing_CT_references':missing_original}

