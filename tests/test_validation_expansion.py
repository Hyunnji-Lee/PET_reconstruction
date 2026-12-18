import unittest
import numpy as np
from scripts.data.expand_brainweb_validation import area_matrix,area,block_mean,choose_slices,circle,masks


class ValidationExpansionTest(unittest.TestCase):
    def test_physical_mean_and_roi_area_preservation(self):
        matrix=area_matrix(217,128)
        constant=np.full((217,217),3.5,dtype=np.float32)
        self.assertTrue(np.allclose(area(constant,matrix),3.5))
        roi=circle((100,100)).astype(np.float32)
        resized=area(roi,matrix)
        self.assertAlmostEqual(float(resized.sum())*(217/128)**2,float(roi.sum()),places=4)

    def test_native_half_mm_blocks(self):
        x=np.arange(64,dtype=np.float32).reshape(4,4,4)
        self.assertEqual(block_mean(x).shape,(2,2,2))
        self.assertAlmostEqual(float(block_mean(x)[0,0,0]),float(x[:2,:2,:2].mean()))

    def test_slice_selection_keeps_original_and_spreads(self):
        feasible=range(23,139);required=[26,84,131]
        a=choose_slices(feasible,required)
        self.assertEqual(len(a),60);self.assertEqual(len(set(a)),60)
        self.assertTrue(set(required)<=set(a));self.assertLessEqual(max(np.diff(a)),3)

    def test_target_and_reference_confidence_are_distinct(self):
        # Target fits crisp WM and has a confident center; fuzzy peripheral
        # membership need not satisfy the reference's stricter conditions.
        labels=np.full((1,217,217),3,dtype=np.uint8)
        wm=np.full_like(labels,.9,dtype=np.float32);gm=np.zeros_like(wm)
        gm[0,100,100]=.08
        target,ref=masks(dict(labels=labels,wm=wm,gm=gm),0,(100,100))
        self.assertTrue(target[100,100]);self.assertFalse(ref[100,100]);self.assertTrue(ref[20,20])
        wm[0,100,105]=.7
        target,ref=masks(dict(labels=labels,wm=wm,gm=gm),0,(100,100))
        self.assertTrue(target[100,105]);self.assertFalse(ref[100,105])


if __name__=='__main__':unittest.main()
