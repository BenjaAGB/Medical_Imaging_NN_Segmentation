"""Physical fallback, completeness and variable context regression cases."""
from tests.test_pipeline import ct,contour,rt
from types import SimpleNamespace as S
import unittest
import numpy as np
from Dataset_Generation.geometry import resolve_contour
from Dataset_Generation.masks import build_masks
from Dataset_Generation.sampling import physical_neighbors


class TestGeometryV2(unittest.TestCase):
    config={'roi_mapping':{},'plane_tolerance_mm':0.1}
    def test_geometry_valid(self):
        a=resolve_contour(contour(uid='missing'),[ct(0)],'frame')
        self.assertEqual(a['method'],'geometry'); self.assertTrue(a['reference_disagrees'])
    def test_ambiguous(self):
        a=resolve_contour(contour(uid='missing',z=.04),[ct(0),ct(.08)],'frame')
        self.assertEqual(a['method'],'unresolved'); self.assertIn('ambiguous',a['reason'])
    def test_frame(self):
        self.assertEqual(resolve_contour(contour(uid='missing'),[ct(0)],'other')['method'],'unresolved')
    def test_oblique(self):
        d=ct(0,orientation=(1,0,0,0,0,-1)); c=contour(uid='missing')
        pts=np.asarray(c.ContourData).reshape(-1,3); pts[:,2]=-pts[:,1];pts[:,1]=0;c.ContourData=pts.ravel().tolist()
        self.assertEqual(resolve_contour(c,[d],'frame')['method'],'geometry')
    def test_plane_tolerance(self):
        self.assertEqual(resolve_contour(contour(uid='missing',z=.09),[ct(0)],'frame')['method'],'geometry')
        self.assertEqual(resolve_contour(contour(uid='missing',z=.11),[ct(0)],'frame')['method'],'unresolved')
    def test_existing_uid_conflict_not_replaced(self):
        a=resolve_contour(contour(uid='0',z=3),[ct(0),ct(3)],'frame')
        self.assertEqual(a['method'],'unresolved');self.assertTrue(a['reference_disagrees'])
    def test_same_slice_missing_invalidates_positive(self):
        m,q,_=build_masks(rt([contour(),contour(uid='missing',lo=9,hi=10)]),[ct(0)],['A'],self.config)
        self.assertFalse(q[0]['slice_loss_valid'][0]);self.assertFalse(m.any())
    def test_other_slice_rescued_no_unknown_background(self):
        m,q,_=build_masks(rt([contour(),contour(uid='missing',z=3)]),[ct(0),ct(3),ct(6)],['A'],self.config)
        self.assertEqual(q[0]['slice_loss_valid'],[True,False,False]);self.assertTrue(m[0,0].any())
    def test_malformed_poison_channel(self):
        c=contour(uid='missing');c.ContourData=[1,2]
        m,q,_=build_masks(rt([contour(),c]),[ct(0),ct(3)],['A'],self.config)
        self.assertFalse(any(q[0]['slice_loss_valid']));self.assertFalse(m.any())
    def test_outside_grid_contour_allows_local_positive(self):
        _,q,_=build_masks(rt([contour(),contour(uid='missing',z=20)]),[ct(0),ct(3)],['A'],self.config)
        self.assertEqual(q[0]['slice_loss_valid'],[True,False])
    def test_nonplanar_cannot_enable_local_slice(self):
        c=contour(uid='missing');c.ContourData[2]=3
        m,q,_=build_masks(rt([contour(),c]),[ct(0),ct(3)],['A'],self.config)
        self.assertFalse(m.any());self.assertFalse(any(q[0]['slice_loss_valid']))
    def test_complete_negative_and_absent(self):
        _,q,_=build_masks(rt([contour()]),[ct(0),ct(3)],['A','B'],self.config)
        self.assertEqual(q[0]['slice_states'],['positive','negative_verified'])
        self.assertEqual(q[1]['slice_loss_valid'],[False,False])
    def test_other_series_uid_never_rescued(self):
        _,q,_=build_masks(rt([contour(uid='other')]),[ct(0)],['A'],self.config|{'other_series_uids':['other']})
        self.assertFalse(q[0]['slice_loss_valid'][0])
    def test_neighbors_3_5_and_asymmetric(self):
        ns,_=physical_neighbors(1,{'positions_mm':[0,3,8]},5)
        self.assertEqual(ns,[0,1,2])
        self.assertEqual(physical_neighbors(1,{'positions_mm':[0,5,10]},5)[0],[0,1,2])
    def test_missing_side(self):
        self.assertIsNone(physical_neighbors(0,{'positions_mm':[0,3,8]})[0])
    def test_distant(self):
        self.assertIsNone(physical_neighbors(1,{'positions_mm':[0,3,8.01]})[0])
    def test_incompatible_skip(self):
        self.assertEqual(physical_neighbors(2,{'positions_mm':[0,2,3,8],'compatible_slices':[True,False,True,True]})[0],[0,2,3])
    def test_ties(self):
        self.assertIsNone(physical_neighbors(2,{'positions_mm':[0,0,3,8]})[0])
    def test_bad_grid(self):
        d=ct(3);d.PixelSpacing=[2,1]
        self.assertEqual(resolve_contour(contour(uid='missing'),[ct(0),d],'frame')['method'],'unresolved')


if __name__=='__main__': unittest.main()
