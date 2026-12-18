import unittest
import numpy as np
from scipy import ndimage
from scripts.diagnostics.diagnose_static_structure import OFFSETS,sample_profiles,make_probes,profile_metrics,highpass_metrics


class StructuralDiagnosisTest(unittest.TestCase):
    def test_identical_profiles(self):
        p=np.tile(1+3/(1+np.exp(-4*OFFSETS)),(5,1))
        r=profile_metrics(p,p)
        self.assertAlmostEqual(r['profile_contrast_recovery'],1)
        self.assertAlmostEqual(r['peak_offset_mae_pixels'],0)
        self.assertAlmostEqual(r['contrast_normalized_profile_mae'],0)

    def test_contrast_and_shift_separated(self):
        p=np.tile(1+3/(1+np.exp(-4*OFFSETS)),(4,1))
        r=profile_metrics(p,.6*p+2)
        self.assertAlmostEqual(r['profile_contrast_recovery'],.6)
        self.assertLess(r['contrast_normalized_profile_mae'],1e-12)
        shifted=np.tile(1+3/(1+np.exp(-4*(OFFSETS-.5))),(4,1))
        r=profile_metrics(p,shifted)
        self.assertAlmostEqual(r['peak_offset_mae_pixels'],.5)

    def test_probes_orientation_and_exclusion(self):
        labels=np.full((24,24),3,dtype=np.int16);labels[:,12:]=2
        truth=np.where(labels==3,1.,4.)
        centers,normals=make_probes(truth,labels,np.zeros_like(labels,dtype=bool))
        p=sample_profiles(truth,centers,normals)
        self.assertTrue(len(p)>0)
        self.assertTrue(np.all(p[:,-1]>p[:,0]))
        c,n=make_probes(truth,labels,np.ones_like(labels,dtype=bool))
        self.assertEqual(len(c),0)

    def test_highpass_affine_gain_and_orthogonal_error(self):
        rng=np.random.default_rng(12);gt=ndimage.gaussian_filter(rng.normal(size=(32,32)),1)
        mask=np.ones_like(gt,dtype=bool)
        r=highpass_metrics(gt,.6*gt+2,mask,1.5)
        self.assertAlmostEqual(r['signal_gain'],.6)
        self.assertAlmostEqual(r['cosine'],1)
        self.assertLess(r['orthogonal_error_ratio'],1e-12)
        noisy=highpass_metrics(gt,.6*gt+rng.normal(size=gt.shape),mask,1.5)
        self.assertGreater(noisy['orthogonal_error_ratio'],r['orthogonal_error_ratio'])


if __name__=='__main__':unittest.main()
