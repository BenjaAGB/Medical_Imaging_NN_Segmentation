import unittest,tempfile
from pathlib import Path
from types import SimpleNamespace as S
from Dataset_Generation.ct_duplicates import collapse_ct_copies
from Dataset_Generation.geometry import GeometryError

class TestCTCopies(unittest.TestCase):
    def test_exact_same_SOP_copies_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b';a.write_bytes(b'ct_object');b.write_bytes(b'ct_object')
            items=[(b,S(SOPInstanceUID='synthetic')),(a,S(SOPInstanceUID='synthetic'))]
            kept,audit=collapse_ct_copies(items,'collapse_byte_identical')
            self.assertEqual(len(kept),1);self.assertEqual(kept[0][0],a);self.assertEqual(audit[0]['copies_collapsed'],1)
            self.assertTrue(a.exists() and b.exists())
            self.assertEqual(len(collapse_ct_copies(items)[0]),2)
    def test_conflicting_same_UID_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b';a.write_bytes(b'a');b.write_bytes(b'b')
            with self.assertRaises(GeometryError):collapse_ct_copies([(a,S(SOPInstanceUID='same')),(b,S(SOPInstanceUID='same'))],'collapse_byte_identical')
    def test_different_UID_not_collapsed(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b';a.write_bytes(b'same');b.write_bytes(b'same')
            kept,audit=collapse_ct_copies([(a,S(SOPInstanceUID='a')),(b,S(SOPInstanceUID='b'))],'collapse_byte_identical')
            self.assertEqual(len(kept),2);self.assertFalse(audit)
