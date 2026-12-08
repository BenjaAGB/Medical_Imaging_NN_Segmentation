import unittest
import numpy as np
from tests.test_pipeline import ct
from Dataset_Generation.independent_affine import source_affines,candidates

class TestIndependentBatch(unittest.TestCase):
 def test_unique_and_physically_distinct(self):
  slices=[ct(0),ct(3),ct(5)];pts=np.array([[2,2,3],[8,2,3],[8,8,3],[2,8,3]],float)
  self.assertEqual(candidates(pts,source_affines(slices),.1),[1]);self.assertEqual(candidates(pts+[0,0,.11],source_affines(slices),.1),[])
 def test_ambiguous_planes_and_bounds(self):
  slices=[ct(0),ct(.05)];pts=np.array([[2,2,0],[8,2,0],[8,8,0]])
  self.assertEqual(candidates(pts,source_affines(slices),.1),[0,1]);self.assertEqual(candidates(pts+[20,0,0],source_affines(slices),.1),[])
 def test_oblique_anisotropic_matches_scalar_solves(self):
  slices=[ct(z,orientation=[1,0,0,0,.8,.6]) for z in [0,3,5]]
  for j,d in enumerate(slices):d.ImagePositionPatient=(np.array([10,20,30])+np.array([0,-.6,.8])*j*3).tolist();d.PixelSpacing=[1.7,.6]
  pts=np.array(slices[1].ImagePositionPatient)+np.array([[2,2],[8,2],[8,8],[2,8]])[:,0,None]*[.6,0,0]+np.array([[2,2],[8,2],[8,8],[2,8]])[:,1,None]*[0,1.36,1.02]
  self.assertEqual(candidates(pts,source_affines(slices),.1),[1])
  bases,origins,bounds=source_affines(slices);expected=[]
  for i in range(len(slices)):
   pix=np.linalg.solve(bases[i],(pts-origins[i]).T).T
   if abs(pix[:,2]).max()<=.1 and pix[:,:2].min()>=-.5 and (pix[:,:2].max(axis=0)<=bounds[i]).all():expected.append(i)
  self.assertEqual(candidates(pts,(bases,origins,bounds),.1),expected)
