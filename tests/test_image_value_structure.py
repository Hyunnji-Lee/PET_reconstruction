import unittest
import numpy as np
from scripts.diagnostics.analyze_image_value_structure import analyze,optimal_mae_gain,ssim_parts
from scripts.evaluation.evaluate_cfm_posterior import image_metrics


class ValueStructureTests(unittest.TestCase):
    def test_weighted_median_gain_minimizes_absolute_error(self):
        truth=np.array([1.,10.]);prediction=np.array([100.,1.])
        gain=optimal_mae_gain(truth,prediction)
        self.assertAlmostEqual(gain,.01)
        for other in [0.,.02,1.,5.,10.]:
            self.assertLessEqual(np.abs(gain*prediction-truth).sum(),np.abs(other*prediction-truth).sum()+1e-10)

    def test_affine_oracle_recovers_pure_gain_offset_error(self):
        rng=np.random.default_rng(53);truth=rng.uniform(.5,4,(24,24));prediction=1.5*truth+.2
        mask=np.ones_like(truth,dtype=bool);labels=np.full(truth.shape,2)
        row=analyze(truth,prediction,mask,labels)
        self.assertGreater(row['brain_mae'],.5)
        self.assertLess(row['oracle_affine_mae'],1e-12)
        self.assertAlmostEqual(row['oracle_affine_a'],2/3)
        self.assertAlmostEqual(row['oracle_affine_b'],-.2/1.5)

    def test_ssim_components_sum_exactly_to_original_metric_error(self):
        rng=np.random.default_rng(52);truth=rng.uniform(0,4,(24,24));prediction=np.maximum(truth+rng.normal(0,.3,truth.shape),0)
        mask=np.ones_like(truth,dtype=bool)
        p=ssim_parts(truth,prediction,mask);original=image_metrics(truth,prediction,mask)['ssim']
        self.assertAlmostEqual(p['ssim_factor_product'],original,places=12)
        self.assertAlmostEqual(sum(p[k] for k in ['luminance_error','contrast_error','local_correlation_error']),1-original,places=12)


if __name__=='__main__':unittest.main()
