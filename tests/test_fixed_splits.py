"""Maintain established patient holdouts when a source release grows the cohort."""
import unittest
from tests.test_pipeline import split_patients


class TestFixedSplits(unittest.TestCase):
    def test_previous_patients_preserved_and_quotas(self):
        patients=[f'P{i:03d}' for i in range(101)]
        old=split_patients(patients[:23]);fixed={p:s for s,ps in old.items() for p in ps}
        new=split_patients(patients,fixed=fixed)
        self.assertEqual([len(new[s]) for s in ['train','val','test']],[70,15,16])
        for p,s in fixed.items():self.assertIn(p,new[s])
        self.assertEqual(new,split_patients(list(reversed(patients)),fixed=fixed))
        self.assertEqual(len(set(p for ps in new.values() for p in ps)),101)
    def test_infeasible_fixed_quota_fails(self):
        with self.assertRaises(ValueError):split_patients(['A','B'],fixed={'A':'val'})
    def test_excluded_patients_not_added(self):
        result=split_patients(['A','B','C'],fixed={'missing':'test','A':'test'})
        self.assertEqual(set(p for ps in result.values() for p in ps),{'A','B','C'})
