"""Contracts of the supported image CFM after removing legacy branches."""
import unittest
import torch
from models.conditional_fm import ConditionalFMUNet


class MinimalModelTests(unittest.TestCase):
    def test_removed_modes_fail_instead_of_silently_changing_checkpoint(self):
        for kwargs in [dict(conditioning='global-fbp'),dict(image_transform='log1p'),
                       dict(activity_state='coupled'),dict(representation='block_activity')]:
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):ConditionalFMUNet(**kwargs)

    def test_state_dict_roundtrip_and_no_roi_condition(self):
        torch.manual_seed(43)
        model=ConditionalFMUNet(base_channels=8,activity_state_weight=5.005532446958458).eval()
        other=ConditionalFMUNet(**model.get_config()).eval();other.load_state_dict(model.state_dict())
        state=torch.rand(1,1,16,16);condition=torch.rand_like(state);sino=torch.rand(1,1,90,128)
        time=torch.tensor([.4]);dose=torch.tensor([1.]);mask=torch.ones_like(state)
        a=model(state,time,sino,None,None,dose,spatial_condition=condition)
        b=other(state,time,sino,mask,mask,dose,spatial_condition=condition)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertEqual(a.shape,state.shape)

if __name__=='__main__':unittest.main()
