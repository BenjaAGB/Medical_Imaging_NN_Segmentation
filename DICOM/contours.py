import numpy as np
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from skimage.measure import find_contours

def contours_from_mask(mask,ct,kind):
    result=[]
    for z,plane in enumerate(mask):
        if not plane.any():continue
        ds=ct[z];ipp=np.asarray(ds.ImagePositionPatient,float);iop=np.asarray(ds.ImageOrientationPatient,float);spacing=np.asarray(ds.PixelSpacing,float)
        # Padding closes shapes at image borders; half-pixel edges preserve pixel-center membership.
        for boundary in find_contours(np.pad(plane,1),.5,fully_connected='low'):
            rc=boundary[:-1]-1
            if len(rc)<3 or not np.array_equal(boundary[0],boundary[-1]):raise ValueError('Unrepresentable open contour')
            xyz=ipp+rc[:,1,None]*spacing[1]*iop[:3]+rc[:,0,None]*spacing[0]*iop[3:]
            contour=Dataset();contour.ContourNumber=len(result)+1;contour.ContourGeometricType=kind
            contour.NumberOfContourPoints=len(xyz);contour.ContourData=[format(float(x),'.10g') for x in xyz.ravel()]
            ref=Dataset();ref.ReferencedSOPClassUID=ds.SOPClassUID;ref.ReferencedSOPInstanceUID=ds.SOPInstanceUID
            contour.ContourImageSequence=Sequence([ref]);result.append(contour)
    return result

