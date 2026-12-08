"""Batched independent affine solves; identical physical tests on every CT plane."""
import numpy as np

def source_affines(slices):
    bases=[];origins=[];bounds=[]
    for ds in slices:
        iop=np.asarray(ds.ImageOrientationPatient,float)
        bases.append(np.column_stack([iop[:3]*float(ds.PixelSpacing[1]),iop[3:]*float(ds.PixelSpacing[0]),np.cross(iop[:3],iop[3:])]))
        origins.append(np.asarray(ds.ImagePositionPatient,float));bounds.append([float(ds.Columns)-.5,float(ds.Rows)-.5])
    return np.asarray(bases),np.asarray(origins),np.asarray(bounds)

def candidates(points,affines,tolerance):
    bases,origins,bounds=affines
    pixels=np.linalg.solve(bases,(np.asarray(points,float)[None]-origins[:,None]).transpose(0,2,1)).transpose(0,2,1)
    valid=(np.max(np.abs(pixels[:,:,2]),axis=1)<=tolerance)&(np.min(pixels[:,:,0],axis=1)>=-.5)&(np.max(pixels[:,:,0],axis=1)<=bounds[:,0])&(np.min(pixels[:,:,1],axis=1)>=-.5)&(np.max(pixels[:,:,1],axis=1)<=bounds[:,1])
    return np.flatnonzero(valid).tolist()
