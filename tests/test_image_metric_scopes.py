import unittest
import numpy as np
from scripts.evaluation.evaluate_cfm_posterior import scoped_image_metrics


class ImageMetricScopeTests(unittest.TestCase):
    def test_full_mae_rmse_and_exact_region_contributions(self):
        mask=np.zeros((4,4),bool);mask[1:3,1:3]=True
        truth=np.zeros((4,4),np.float32);truth[mask]=2
        image=np.full((4,4),.2,np.float32);image[mask]=3
        m=scoped_image_metrics(truth,image,mask)
        self.assertAlmostEqual(m['mae'],1.)
        self.assertAlmostEqual(m['full_mae'],.4,places=6)
        self.assertAlmostEqual(m['full_rmse'],np.sqrt(.28),places=6)
        self.assertAlmostEqual(m['brain_fraction'],.25)
        self.assertAlmostEqual(m['brain_full_mae_contribution'],.25)
        self.assertAlmostEqual(m['outside_full_mae_contribution'],.15,places=6)
        self.assertAlmostEqual(m['full_mae'],m['brain_full_mae_contribution']+m['outside_full_mae_contribution'],places=6)

    def test_outside_brain_is_not_synonymous_with_zero_gt(self):
        truth=np.zeros((4,4),np.float32);truth[1:3,1:3]=2;truth[0,0]=.5
        mask=np.zeros_like(truth,dtype=bool);mask[1:3,1:3]=True
        image=truth.copy();image[0,0]=1.5
        m=scoped_image_metrics(truth,image,mask)
        self.assertAlmostEqual(m['mae'],0.)
        self.assertAlmostEqual(m['full_mae'],1/16)
        self.assertAlmostEqual(m['zero_gt_mae'],0.)
        self.assertAlmostEqual(m['outside_brain_mae'],1/12)

    def test_full_scores_are_independent_of_selected_brain_mask(self):
        truth=np.arange(16,dtype=np.float32).reshape(4,4)/4
        image=truth*.8
        a=np.ones((4,4),bool);b=a.copy();b[:2]=False
        first=scoped_image_metrics(truth,image,a);second=scoped_image_metrics(truth,image,b)
        for field in ['full_mae','full_rmse','full_nrmse','full_psnr_db','full_ssim']:self.assertEqual(first[field],second[field])
        self.assertNotEqual(first['mae'],second['mae'])


if __name__=='__main__':unittest.main()
