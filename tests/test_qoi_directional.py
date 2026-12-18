import unittest
import numpy as np
import torch
from unittest.mock import patch
from models.qoi_directional import static_basis,metric_terms,relative_adjoint_basis


class QoiDirectionalTests(unittest.TestCase):
    def test_metric_trace_action_and_common_scale_error(self):
        target=torch.tensor([[[[2.,2.],[1.,1.]]]])/6
        mt=torch.tensor([[[[1.,1.],[0.,0.]]]]);mr=1-mt
        basis,coef=static_basis(target,mt,mr)
        total=0.
        for index in range(4):
            e=torch.zeros_like(target);e.flatten()[index]=1
            total+=float(metric_terms(e,basis,coef))
        self.assertAlmostEqual(total,1.,places=6)
        error=(target*.1).clone().requires_grad_(True)
        value,action=metric_terms(error,basis,coef,True);gradient=torch.autograd.grad(value.sum(),error)[0]
        torch.testing.assert_close(gradient.flatten(1),2*action)
        # Equal multiplicative errors cancel in ratio, but T/R terms retain them.
        projected=(basis*error.flatten(1)[:,None]).sum(2)
        torch.testing.assert_close(projected[:,0]-projected[:,1],torch.zeros(1),atol=1e-7,rtol=0)
        self.assertGreater(float(value),0)

    def test_transport_basis_matches_finite_functional_jacobian(self):
        state=torch.tensor([[[[.4,.3],[.2,.25]]]],dtype=torch.float64)
        mt=torch.tensor([[[[1.,1.],[0.,0.]]]],dtype=torch.float64);mr=1-mt
        means=torch.tensor([[2.,1.]],dtype=torch.float64)
        def field(t,x):return .2*x+.01
        b,c,trace=relative_adjoint_basis(field,state,.25,mt,mr,means,6.,8)
        def read(x):
            for k in range(2,8):x=x+field(k/8,x)/8
            physical=x*6;pt=(physical*mt).sum()/mt.sum();pr=(physical*mr).sum()/mr.sum()
            return torch.stack((pt/2,pr,pt/pr/2))
        raw=b*trace.sqrt()[:,None,None]
        pq=c[:,0,None]*raw[:,0]+c[:,1,None]*raw[:,1]
        directions=torch.cat((raw,pq[:,None]),1)[0]
        for index in range(4):
            delta=torch.zeros_like(state);delta.flatten()[index]=1e-6
            fd=(read(state+delta)-read(state-delta))/2e-6
            torch.testing.assert_close(fd,directions[:,index],atol=1e-8,rtol=1e-8)

    def test_metric_is_invariant_to_common_basis_scale(self):
        torch.manual_seed(18);error=torch.randn(3,1,4,4);basis=torch.randn(3,2,16);coef=torch.randn(3,2)
        torch.testing.assert_close(metric_terms(error,basis,coef),metric_terms(error,basis*7,coef))
        with self.assertRaises(ValueError):static_basis(torch.ones(1,1,2,2),torch.zeros(1,1,2,2),torch.ones(1,1,2,2))

    def test_training_metric_does_not_enter_validation_or_change_rng(self):
        from scripts.training.train_conditional_fm import flow_matching_loss
        class Model(torch.nn.Module):
            conditioning='global-osem';source_distribution='osem';source_space='activity';source_noise_std=1.;image_transform='linear'
            def forward(self,state,*args,**kwargs):return state*.1
        x=torch.ones(2,1,4,4)
        batch=dict(target=x,target_roi=x,reference_roi=x,case_index=torch.arange(2),expected_sinogram=x*3,observed_sinogram=x*3,total_counts=torch.ones(2)*48,attenuation_factors=x,acquisition_scale=torch.ones(2,1,1,1))
        calls=[]
        def metric(error,time,batch,target):calls.append(error);return error.square().mean()*2
        for training in [True,False]:
            states=[];values=[]
            for active in [False,True]:
                torch.manual_seed(19)
                with patch('scripts.training.train_conditional_fm.osem_condition',return_value=(x,x*6)):
                    values.append(flow_matching_loss(Model(),batch,torch.device('cpu'),training,qoi_metric=metric if active else None))
                states.append(torch.get_rng_state())
            self.assertTrue(torch.equal(*states))
            torch.testing.assert_close(values[1],values[0]*(2 if training else 1))
        self.assertEqual(len(calls),1)

    def test_case_and_time_lookup_keeps_anatomical_alignment(self):
        import json
        import tempfile
        from pathlib import Path
        from models.qoi_directional import CaseDirectionalMetric
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);basis=np.zeros((2,2,2,1,2),dtype=np.float16)
            basis[0,0,:,0,:]=[[1,0],[0,2]];basis[0,1,:,0,:]=[[3,0],[0,1]]
            basis[1]=basis[0,::-1]
            coef=np.broadcast_to([1.,-1.],(2,2,2)).astype(np.float32)
            np.save(root/'basis.npy',basis);np.save(root/'ratio_coefficients.npy',coef)
            keys=['case_a|count20','case_b|count20']
            config=dict(status='complete',kind='case_aligned_linear_pet_adjoint_metric',data_root=str(root),activity_scale=6.,case_keys=keys,rho=.1,times=[.25,.75],basis_shape=list(basis.shape))
            (root/'manifest.json').write_text(json.dumps(config))
            metric=CaseDirectionalMetric(root,'adjoint',root,keys)
            error=torch.tensor([[[[1.,0.]]],[[[2.,0.]]]],requires_grad=True)
            result=metric(error,torch.tensor([.1,.9]),{'case_index':torch.tensor([1,0])},torch.ones_like(error))
            # Both selected rows must be diag(18,2)/20 (with offdiag -3/20).
            single=.9*.5+.1*(18/20)
            expected=(single+4*single)/2
            self.assertAlmostEqual(float(result.detach()),expected,places=6)
            result.backward();self.assertTrue(torch.isfinite(error.grad).all())
            with self.assertRaises(ValueError):CaseDirectionalMetric(root,'adjoint',root,keys[::-1])


if __name__=='__main__':unittest.main()
