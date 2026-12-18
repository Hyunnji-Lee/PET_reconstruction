import unittest
import numpy as np
import torch
from scipy import ndimage
from models.qoi_boundary_metric import boundary_terms,BoundaryMetric
from scripts.training.run_qoi_boundary_contrast import patch_bank


class LocalBoundaryMetricTest(unittest.TestCase):
    def test_projection_and_gradient_action(self):
        e=torch.tensor([[[[1.,-1.,0.,0.]]]],requires_grad=True)
        idx=torch.tensor([[[0,1],[0,1]]]);w=torch.tensor([[[1.,-1.],[1.,-1.]]])/2**.5
        value,action=boundary_terms(e,idx,w)
        self.assertAlmostEqual(float(value.detach()),2.,places=6)
        grad=torch.autograd.grad(value.sum(),e)[0].flatten(1)
        self.assertTrue(torch.allclose(grad,2*action))

    def test_separate_queries_do_not_cancel(self):
        e=torch.tensor([[[[1.,-1.]]]])
        value,_=boundary_terms(e,torch.tensor([[[0],[1]]]),torch.ones(1,2,1))
        self.assertEqual(float(value),1.)

    def build(self):
        labels=np.full((128,128),3,dtype=np.uint8);labels[:,64:]=2
        target=np.zeros_like(labels);target[55:64,60:69]=1
        indices,weights,_,_=patch_bank(labels,target,np.random.default_rng(3))
        return target,dict(indices=torch.tensor(indices)[None].long(),weights=torch.tensor(weights)[None],case_to_group=torch.tensor([0,0]))

    def test_bank_is_normalized_and_lesion_margin_excluded(self):
        target,bank=self.build();w=bank['weights'].numpy();idx=bank['indices'].numpy()
        self.assertTrue(np.allclose((w*w).sum(2),1,atol=1e-6));self.assertLess(abs(w.sum(2)).max(),1e-6)
        exclude=ndimage.binary_dilation(target>0,iterations=4).ravel()
        self.assertFalse(exclude[idx[w!=0]].any())
        value,_=boundary_terms(torch.ones(1,1,128,128),bank['indices'],bank['weights'])
        self.assertLess(float(value),1e-12)

    def test_loss_decomposition_and_private_rng(self):
        _,bank=self.build();torch.manual_seed(21);e=torch.randn(2,1,128,128)
        target=torch.ones_like(e)/3;mt=torch.zeros_like(e);mt[:,:,:64]=1;mr=1-mt
        batch=dict(case_index=torch.tensor([0,1]),target_roi=mt,reference_roi=mr)
        before=torch.get_rng_state().clone()
        metric=BoundaryMetric('D',bank,.01,.005,torch.Generator().manual_seed(88))
        loss=metric(e,torch.tensor([.2,.8]),batch,target);full,q,b=metric.losses
        self.assertTrue(torch.allclose(loss,.99*full+.01*q+.005*b))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        baseline=BoundaryMetric('A',bank,.01,0.,torch.Generator().manual_seed(88))
        self.assertTrue(torch.allclose(baseline(e,torch.tensor([.2,.8]),batch,target),e.square().mean()))


if __name__=='__main__':unittest.main()
