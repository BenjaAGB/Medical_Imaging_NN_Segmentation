"""Authorized names never authorize geometry merges, holes, background, or laterality flips."""
import unittest
from copy import deepcopy
from types import SimpleNamespace as S
import numpy as np
from tests.test_pipeline import ct,contour,rt
from Dataset_Generation.masks import build_masks
from Functions.common import ROIS
ALIASES={'BULBO PENEANO':'BULBO','BULO':'BULBO','vs':'VS','RECTIO':'RECTO'}
class TestROIReview(unittest.TestCase):
    cfg={'roi_mapping':ALIASES,'plane_tolerance_mm':.1}
    def alias_case(self,source,canonical):
        r=rt([contour()]);r.StructureSetROISequence[0].ROIName=source;log=[]
        m,q,_=build_masks(r,[ct(0)],ROIS,self.cfg,log);k=ROIS.index(canonical)
        self.assertTrue(m[k].any());self.assertTrue(q[k]['slice_loss_valid'][0]);self.assertEqual(log[0]['source_roi'],source)
        self.assertEqual(q[k]['slice_review_status'][0],'automatically_verified')
        self.assertFalse(any(q[j]['slice_loss_valid'][0] for j in range(6) if j!=k))
    def test_bulbo_peneano(self):self.alias_case('BULBO PENEANO','BULBO')
    def test_bulo(self):self.alias_case('BULO','BULBO')
    def test_lowercase_vs(self):self.alias_case('vs','VS')
    def test_rectio(self):self.alias_case('RECTIO','RECTO')
    def test_alias_canonical_different_geometry_collision_not_merged(self):
        r=rt([contour()]);r.StructureSetROISequence[0].ROIName='BULO';roi=deepcopy(r.StructureSetROISequence[0]);roi.ROINumber=2;roi.ROIName='BULBO';r.StructureSetROISequence.append(roi);r.ROIContourSequence.append(S(ReferencedROINumber=2,ContourSequence=[contour(lo=3,hi=7)]))
        m,q,_=build_masks(r,[ct(0)],ROIS,self.cfg);self.assertFalse(m.any());self.assertFalse(q[2]['slice_loss_valid'][0]);self.assertIn('multiple ROIs map to same channel; merge not authorized',q[2]['issues'])
    def test_alias_canonical_identical_geometry_collision_stays_explicit(self):
        r=rt([contour()]);r.StructureSetROISequence[0].ROIName='BULO';roi=deepcopy(r.StructureSetROISequence[0]);roi.ROINumber=2;roi.ROIName='BULBO';r.StructureSetROISequence.append(roi);r.ROIContourSequence.append(S(ReferencedROINumber=2,ContourSequence=[contour()]))
        m,q,_=build_masks(r,[ct(0)],ROIS,self.cfg);self.assertFalse(m.any());self.assertFalse(q[2]['slice_loss_valid'][0])
    def test_nested_plane_unknown_other_positive_preserved(self):
        r=rt([contour(),contour(lo=4,hi=6),contour(uid='3',z=3)]);r.StructureSetROISequence[0].ROIName='RECTO'
        m,q,_=build_masks(r,[ct(0),ct(3)],ROIS,self.cfg)
        self.assertFalse(m[1,0].any());self.assertFalse(q[1]['slice_loss_valid'][0]);self.assertTrue(m[1,1].any());self.assertTrue(q[1]['slice_loss_valid'][1]);self.assertEqual(q[1]['slice_review_status'][0],'requires_review')
    def test_P088_one_femur_missing_keeps_other(self):
        r=rt([contour()]);r.StructureSetROISequence[0].ROIName='FEMUR IZQ'
        m,q,_=build_masks(r,[ct(0)],ROIS,self.cfg);self.assertTrue(m[4].any());self.assertTrue(q[4]['slice_loss_valid'][0]);self.assertFalse(q[3]['slice_loss_valid'][0]);self.assertFalse(m[3].any())
    def test_no_ground_truth_never_negative_verified(self):
        r=rt([]);r.StructureSetROISequence[0].ROIName='BULO'
        m,q,_=build_masks(r,[ct(0)],ROIS,self.cfg);self.assertFalse(m.any());self.assertFalse(q[2]['slice_loss_valid'][0]);self.assertNotEqual(q[2]['slice_states'][0],'negative_verified')
    def test_alias_does_not_bypass_off_plane(self):
        r=rt([contour(z=3)]);r.StructureSetROISequence[0].ROIName='BULO'
        m,q,_=build_masks(r,[ct(0)],ROIS,self.cfg);self.assertFalse(m.any());self.assertFalse(q[2]['slice_loss_valid'][0])

class TestExplicitResearchApprovals(unittest.TestCase):
    def cfg(self,contours,patient='P082'):
        import hashlib
        from Dataset_Generation.roi_review_policy import contour_signature
        return {'roi_mapping':{},'plane_tolerance_mm':.1,'_patient':patient,'nested_contour_approvals':[{'patient':patient,'roi':'RECTO','slice_index':0,'method':'union','review_status':'research_reviewed','sop_uid_sha256':hashlib.sha256(b'0').hexdigest(),'contour_signature_sha256':contour_signature(contours),'approval':'synthetic explicit approval'}]}
    def test_approved_union_pixel_interior_and_validity(self):
        cs=[contour(),contour(lo=4,hi=6)];r=rt(cs);r.StructureSetROISequence[0].ROIName='RECTO'
        m,q,_=build_masks(r,[ct(0)],ROIS,self.cfg(cs));self.assertEqual(int(m[1,0,5,5]),1);self.assertTrue(q[1]['slice_loss_valid'][0]);self.assertEqual(q[1]['slice_review_status'][0],'research_reviewed')
    def test_approval_never_spreads_to_other_patient(self):
        cs=[contour(),contour(lo=4,hi=6)];r=rt(cs);r.StructureSetROISequence[0].ROIName='RECTO';cfg=self.cfg(cs);cfg['_patient']='OTHER'
        m,q,_=build_masks(r,[ct(0)],ROIS,cfg);self.assertFalse(m.any());self.assertFalse(q[1]['slice_loss_valid'][0])
    def test_changed_contours_reject_approval(self):
        cs=[contour(),contour(lo=4,hi=6)];r=rt([contour(),contour(lo=3,hi=6)]);r.StructureSetROISequence[0].ROIName='RECTO'
        with self.assertRaises(ValueError):build_masks(r,[ct(0)],ROIS,self.cfg(cs))
    def test_scoped_name_does_not_spread(self):
        r=rt([contour()]);r.StructureSetROISequence[0].ROIName='Vejiga';cfg={'roi_mapping':{},'plane_tolerance_mm':.1,'roi_mapping_by_patient':{'P098':{'Vejiga':'VEJIGA'}},'_patient':'OTHER'}
        m,q,_=build_masks(r,[ct(0)],ROIS,cfg);self.assertFalse(m.any());cfg['_patient']='P098';m,q,_=build_masks(r,[ct(0)],ROIS,cfg);self.assertTrue(q[0]['slice_loss_valid'][0])
