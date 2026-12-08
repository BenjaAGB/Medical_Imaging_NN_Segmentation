import numpy as np

def validate_ct(ct):
    if not ct:raise ValueError('No CT')
    a=ct[0];u=np.array(a.ImageOrientationPatient[:3],float);v=np.array(a.ImageOrientationPatient[3:],float);n=np.cross(u,v)
    if not np.allclose([u@u,v@v,u@v],[1,1,0],atol=1e-5):raise ValueError('Invalid orientation')
    base=np.array(a.ImagePositionPatient,float);positions=[];uids=[]
    for ds in ct:
        if str(ds.StudyInstanceUID)!=str(a.StudyInstanceUID) or str(ds.SeriesInstanceUID)!=str(a.SeriesInstanceUID) or str(ds.FrameOfReferenceUID)!=str(a.FrameOfReferenceUID):raise ValueError('Mixed series/frame')
        if (ds.Rows,ds.Columns)!=(a.Rows,a.Columns) or not np.allclose(ds.PixelSpacing,a.PixelSpacing,atol=1e-5) or not np.allclose(ds.ImageOrientationPatient,a.ImageOrientationPatient,atol=1e-5):raise ValueError('Incompatible grid')
        if np.any(np.asarray(ds.PixelSpacing,float)<=0):raise ValueError('Invalid spacing')
        delta=np.array(ds.ImagePositionPatient,float)-base
        if np.linalg.norm(delta-(delta@n)*n)>.05:raise ValueError('In-plane grid drift')
        positions.append(float(np.array(ds.ImagePositionPatient,float)@n));uids.append(str(ds.SOPInstanceUID))
    if len(set(uids))!=len(uids) or np.any(np.diff(positions)<=1e-4):raise ValueError('Duplicate or unordered CT planes')
    return np.array(positions)

