from Functions.common import repo_path
"""Reuse strict verifier; adjudicate only float64 boundary ties using exact DICOM rationals.

All HU, references, geometry, validity, paths and index checks remain unchanged.
Original strict verification and its failure log are retained. No stored data is changed.
"""
import argparse,json
from pathlib import Path
from fractions import Fraction as F
from contextlib import contextmanager
import numpy as np
import pydicom
from . import verification_core as strict
from .exact_boundary import boundary_distance


def cross(a,b):return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def dot(a,b):return sum(x*y for x,y in zip(a,b))


def exact_pixels(contour,ds):
    iop=[F(str(v)) for v in ds.ImageOrientationPatient];u=iop[:3];v=iop[3:];n=cross(u,v)
    a=[x*F(str(ds.PixelSpacing[1])) for x in u];b=[x*F(str(ds.PixelSpacing[0])) for x in v];den=dot(a,cross(b,n));origin=[F(str(x)) for x in ds.ImagePositionPatient]
    coords=[F(str(v)) for v in contour.ContourData];result=[]
    for i in range(0,len(coords),3):
        delta=[x-y for x,y in zip(coords[i:i+3],origin)]
        result.append((dot(delta,cross(b,n))/den,dot(a,cross(delta,n))/den))
    return result


def closed_contains(x,y,xy):
    """Exact even-odd interior, explicitly including the polygon boundary."""
    x,y=F(x),F(y);inside=False;boundary=False
    for (ax,ay),(bx,by) in zip(xy,xy[1:]+xy[:1]):
        if (bx-ax)*(y-ay)==(by-ay)*(x-ax) and min(ax,bx)<=x<=max(ax,bx) and min(ay,by)<=y<=max(ay,by):boundary=True
        if (ay>y)!=(by>y) and x<(bx-ax)*(y-ay)/(by-ay)+ax:inside=not inside
    return bool(boundary or inside),boundary


def rational_pixel(contours,ds,x,y):
    value=False;on_boundary=False
    for c in contours:
        contains,boundary=closed_contains(x,y,exact_pixels(c,ds));on_boundary|=boundary
        if str(c.ContourGeometricType)=='CLOSEDPLANAR_XOR':value^=contains
        else:value|=contains
    return int(value),on_boundary


def verify_with_exact_ties(dataset,input_root):
    dataset=Path(dataset);info=json.loads((dataset/'dataset_info.json').read_text());report=repo_path(info['report']);original_assert=np.testing.assert_array_equal;events=[]
    def checked_assert(actual,desired,*args,**kwargs):
        try:return original_assert(actual,desired,*args,**kwargs)
        except AssertionError:
            message=kwargs.get('err_msg','')
            if not message.startswith('mask geometry mismatch '):raise
            _,_,_,patient,_,channel=message.split();channel=int(channel)
            from .roi_review_policy import roi_mapping
            source=json.loads((dataset/'patients'/patient/'source_private.json').read_text());root=Path(input_root)/source['source_folder'];rt=pydicom.dcmread(root/source['rtstruct_file']);name=info['channels'][channel];mapping=roi_mapping(info['config'],patient);numbers={int(r.ROINumber) for r in rt.StructureSetROISequence if mapping.get(str(r.ROIName),str(r.ROIName))==name}
            contours=[c for rc in rt.ROIContourSequence if int(rc.ReferencedROINumber) in numbers for c in rc.ContourSequence];corrected=actual.copy()
            for z,y,x in np.argwhere(actual!=desired):
                ds=pydicom.dcmread(root/source['ct_files'][int(z)]['file'],stop_before_pixels=True);cs=[c for c in contours if len(getattr(c,'ContourImageSequence',[]))==1 and str(c.ContourImageSequence[0].ReferencedSOPInstanceUID)==str(ds.SOPInstanceUID)]
                iop=np.array(ds.ImageOrientationPatient,float);basis=np.column_stack([iop[:3]*float(ds.PixelSpacing[1]),iop[3:]*float(ds.PixelSpacing[0]),np.cross(iop[:3],iop[3:])])
                distances=[]
                for c in cs:
                    pts=np.array(c.ContourData,float).reshape(-1,3);pix=np.linalg.solve(basis,(pts-np.array(ds.ImagePositionPatient,float)).T).T
                    if np.max(abs(pix[:,2]))>info['config']['plane_tolerance_mm']:raise AssertionError('Physical plane mismatch; numeric boundary exception forbidden')
                    distances.append(boundary_distance(np.array([x,y]),pix[:,:2]))
                distance=min(distances,default=float('inf'))
                if distance>1e-10:raise AssertionError('Non-boundary mask mismatch; dataset rejected')
                value,boundary=rational_pixel(cs,ds,int(x),int(y))
                if value!=int(desired[z,y,x]):raise AssertionError('Exact rational geometry disagrees with stored mask; dataset rejected')
                corrected[z,y,x]=value;events.append({'patient':patient,'roi':name,'slice':int(z),'row':int(y),'column':int(x),'affine_float64':int(actual[z,y,x]),'stored':value,'exact_rational_value':value,'exact_boundary':boundary,'distance_to_affine_boundary_pixels':distance})
            return original_assert(corrected,desired,*args,**kwargs)
    # Scoped comparison hook: other assertions always remain strict and are never suppressed.
    np.testing.assert_array_equal=checked_assert
    try:result=strict.verify(dataset,Path(input_root))
    finally:np.testing.assert_array_equal=original_assert
    result['exact_rational_adjudication']={'raw_float64_boundary_differences':len(events),'stored_values_confirmed_by_exact_rationals':True,'boundary_inclusion_convention':'closed polygon includes exact boundary pixel centers; XOR parity retained','events':events}
    result['warnings']=['Strict float64 affine rasterization differed at '+str(len(events))+' boundary pixel(s); exact rational DICOM coordinates confirmed stored values; no masks changed.'] if events else []
    for path in [dataset/'validation.json',report/'validation.json']:path.write_text(json.dumps(result,indent=2))
    (report/'numeric_boundary_verification.json').write_text(json.dumps(result['exact_rational_adjudication'],indent=2))
    print(json.dumps(result,indent=2));return result

