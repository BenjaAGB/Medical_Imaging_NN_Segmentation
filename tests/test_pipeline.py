"""Synthetic geometry and annotation regression tests; no clinical data."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
from Dataset_Generation.geometry import validate_series, select_series, GeometryError, contour_pixels
from Dataset_Generation.masks import build_masks
from Dataset_Generation.sampling import sample_indices, split_patients


def ct(z,uid=None,orientation=(1,0,0,0,1,0)):
    return S(ImageOrientationPatient=orientation,PixelSpacing=[1,1],ImagePositionPatient=[0,0,z],
             Rows=12,Columns=12,SeriesInstanceUID='series',FrameOfReferenceUID='frame',SOPInstanceUID=uid or str(z))


def contour(uid='0',kind='CLOSED_PLANAR',lo=2,hi=8,z=0):
    return S(ContourImageSequence=[S(ReferencedSOPInstanceUID=uid)],ContourGeometricType=kind,
             NumberOfContourPoints=4,ContourData=[lo,lo,z,hi,lo,z,hi,hi,z,lo,hi,z])


def rt(contours):
    return S(StructureSetROISequence=[S(ROINumber=1,ROIName='A',ReferencedFrameOfReferenceUID='frame')],
             ROIContourSequence=[S(ReferencedROINumber=1,ContourSequence=contours)])


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.config={'roi_mapping':{},'plane_tolerance_mm':0.1,'context_slices':3,
                     'selected_rois':None,'exclude_selection_rois':['External'],
                     'spacing_tolerance_mm':0.05,'spacing_relative_tolerance':0.01}
    def test_order_and_gaps(self):
        items,g=validate_series([(None,ct(z)) for z in [6,0,1,2]])
        self.assertEqual(g['positions_mm'],[0,1,2,6]); self.assertEqual(g['abnormal_edges'],[2])
    def test_oblique_normal_sort(self):
        items=[]
        for y in [2,0,1]:
            d=ct(0,str(y),(1,0,0,0,0,-1)); d.ImagePositionPatient=[0,y,0]; items.append((None,d))
        _,g=validate_series(items); self.assertEqual(g['positions_mm'],[0,1,2])
    def test_duplicate_rejected(self):
        with self.assertRaises(GeometryError): validate_series([(None,ct(0)),(None,ct(0))])
    def test_frame_rejected(self):
        d=ct(1); d.FrameOfReferenceUID='wrong'
        with self.assertRaises(GeometryError): validate_series([(None,ct(0)),(None,d)])
    def test_off_plane_rejected(self):
        with self.assertRaises(GeometryError): contour_pixels(contour(z=1),ct(0))
    def test_xor_hole(self):
        m,q,_=build_masks(rt([contour(kind='CLOSEDPLANAR_XOR'),contour(kind='CLOSEDPLANAR_XOR',lo=4,hi=6)]),[ct(0)],['A'],self.config)
        self.assertTrue(q[0]['reliable']); self.assertEqual(m[0,0,5,5],0); self.assertEqual(m[0,0,3,3],1)
    def test_keyhole_preserves_hole(self):
        c=contour()
        points=[[1,1,0],[10,1,0],[10,10,0],[1,10,0],[1,1,0],
                [3,3,0],[3,7,0],[7,7,0],[7,3,0],[3,3,0],[1,1,0]]
        c.ContourData=np.asarray(points).ravel().tolist(); c.NumberOfContourPoints=len(points)
        m,q,_=build_masks(rt([c]),[ct(0)],['A'],self.config)
        self.assertTrue(q[0]['reliable']); self.assertEqual(m[0,0,5,5],0); self.assertEqual(m[0,0,2,8],1)
    def test_rotated_anisotropic_projection(self):
        d=ct(0,orientation=(0,1,0,-1,0,0)); d.PixelSpacing=[2,3]
        d.ImagePositionPatient=[20,-10,0]
        p=np.asarray([[2,2],[8,2],[8,8],[2,8]])
        physical=np.asarray(d.ImagePositionPatient)+p[:,0,None]*np.asarray([0,3,0])+p[:,1,None]*np.asarray([-2,0,0])
        c=contour(); c.ContourData=physical.ravel().tolist()
        m,q,_=build_masks(rt([c]),[d],['A'],self.config)
        self.assertTrue(q[0]['reliable']); self.assertEqual(int(m.sum()),49)
    def test_missing_reference_unknown(self):
        m,q,_=build_masks(rt([contour(),contour(uid='missing')]),[ct(0)],['A'],self.config)
        self.assertFalse(q[0]['reliable']); self.assertEqual(q[0]['status'],'incomplete_unverifiable'); self.assertFalse(m.any())
    def test_nested_ambiguous(self):
        _,q,_=build_masks(rt([contour(),contour(lo=4,hi=6)]),[ct(0)],['A'],self.config)
        self.assertFalse(q[0]['reliable'])
    def test_overlap_multichannel_absent(self):
        r=rt([contour()]); r.StructureSetROISequence.append(S(ROINumber=2,ROIName='B',ReferencedFrameOfReferenceUID='frame'))
        r.ROIContourSequence.append(S(ReferencedROINumber=2,ContourSequence=[contour()]))
        m,q,_=build_masks(r,[ct(0)],['A','B','C'],self.config)
        self.assertTrue(np.any(m[0]&m[1])); self.assertEqual(q[2]['status'],'absent')
    def test_point_not_mask(self):
        _,q,points=build_masks(rt([contour(kind='POINT')]),[ct(0)],['A'],self.config)
        self.assertEqual(len(points),1); self.assertFalse(q[0]['reliable'])
    def test_neighbors_and_external(self):
        masks=np.ones((2,4,2,2),np.uint8); quality=[{'reliable':True}]*2
        g={'positions_mm':[0,1,2,6],'expected_gap_mm':1}
        centers,ctx,rejected=sample_indices(masks,quality,['A','External'],g,self.config)
        self.assertEqual(centers,[0,1,2,3]); self.assertEqual(ctx,{1:[0,1,2],2:[1,2,3]}); self.assertEqual(len(rejected),2)
        centers,_,_=sample_indices(masks[1:],quality[:1],['External'],g,self.config); self.assertEqual(centers,[])
    def test_partition_reproducible(self):
        patients=[f'P{i}' for i in range(20)]
        a=split_patients(patients); self.assertEqual(a,split_patients(list(reversed(patients))))
        sets=[set(ps) for ps in a.values()]; self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
        self.assertEqual([len(ps) for ps in a.values()],[14,3,3])
    def test_series_reference(self):
        series=S(SeriesInstanceUID='other')
        r=S(ReferencedFrameOfReferenceSequence=[S(FrameOfReferenceUID='frame',RTReferencedStudySequence=[S(RTReferencedSeriesSequence=[series])])])
        item=(None,ct(0))
        self.assertEqual(select_series({'other':[item],'unused':[]},r),('other',[item]))


if __name__=='__main__': unittest.main()
