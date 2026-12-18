import math
import unittest
from unittest.mock import patch
import numpy as np
import torch
from models.activity_coordinates import encode_activity,decode_activity,physical_source
from scripts.training.train_conditional_fm import flow_matching_loss
from scripts.evaluation.evaluate_cfm_posterior import integrate_flow


class ActivityCoordinateTests(unittest.TestCase):
    def test_roundtrip_and_common_physical_source(self):
        x=torch.linspace(0,6,32).reshape(2,1,4,4)
        noise=torch.linspace(-3,3,32).reshape_as(x)
        expected=(x+.7*noise).clamp_min(0)
        for kind in ['linear']:
            torch.testing.assert_close(decode_activity(encode_activity(x,kind),kind),x,atol=1e-6,rtol=1e-6)
            torch.testing.assert_close(decode_activity(physical_source(x,noise,.7,kind),kind),expected,atol=1e-6,rtol=1e-6)

    def test_gt_free_sampler_decodes_identical_sources(self):
        class Zero(torch.nn.Module):
            conditioning='global-osem';source_distribution='osem';source_space='activity';source_noise_std=1.
            def forward(self,state,*args,**kwargs):return torch.zeros_like(state)
        x=torch.linspace(0,4,16).reshape(1,1,4,4);outputs=[]
        for kind in ['linear']:
            model=Zero();model.image_transform=kind
            outputs.append(integrate_flow(model,torch.ones_like(x),None,None,torch.zeros(1),3,32,2,6.,torch.Generator().manual_seed(100),spatial_condition=encode_activity(x,kind),source_activity=x))
        expected=(x+torch.randn(3,1,4,4,generator=torch.Generator().manual_seed(100))).clamp_min(0)[:,0].numpy()[None]
        for result in outputs:np.testing.assert_allclose(result,expected,atol=1e-6,rtol=1e-6)

    def test_training_condition_uses_same_observation_without_roi_input(self):
        class Model(torch.nn.Module):
            source_noise_std=1.
            def forward(self,state,time,*args,**kwargs):self.rois=args[1:3];return state*.1
        x=torch.ones(2,1,4,4);activity=x*.8
        batch=dict(target=x/6,target_roi=x,reference_roi=x,expected_sinogram=x*3,
                   observed_sinogram=x*2,total_counts=torch.ones(2)*48,attenuation_factors=x,acquisition_scale=torch.ones(2,1,1,1))
        torch.manual_seed(18);observed=torch.poisson(batch['expected_sinogram'])
        m=Model()
        with patch('scripts.training.train_conditional_fm.osem_condition',return_value=(activity/6,activity)) as mocked:
            torch.manual_seed(18);loss=flow_matching_loss(m,batch,torch.device('cpu'),True)
        self.assertTrue(torch.isfinite(loss));self.assertEqual(m.rois,(None,None))
        torch.testing.assert_close(mocked.call_args.args[1],observed)

if __name__=='__main__':unittest.main()
