import unittest
import numpy as np
from scripts.diagnostics.analyze_qoi_geometry import ratio_geometry


class QoiGeometryTests(unittest.TestCase):
    def setUp(self):
        self.truth=np.array([[2.,2.],[1.,1.]])
        self.mt=np.array([[.5,1.],[0.,0.]])
        self.mr=np.array([[0.,0.],[1.,.25]])

    def test_exact_finite_error_and_local_gradient(self):
        error=np.array([[.3,-.1],[.2,.4]])
        values,g=ratio_geometry(self.truth,np.stack([self.truth+error,self.truth+.0001*error]),self.mt,self.mr)
        self.assertGreater(abs(values['linear_residual'][0]),.01)
        self.assertLess(abs(values['linear_residual'][1]),1e-8)
        dot=float((g*error).sum());self.assertAlmostEqual(dot,values['linear_prediction'][0],places=12)
        eps=1e-6
        def q(x):return (x*self.mt).sum()/self.mt.sum()/((x*self.mr).sum()/self.mr.sum())
        for index in np.ndindex(self.truth.shape):
            delta=np.zeros_like(self.truth);delta[index]=eps
            self.assertAlmostEqual((q(self.truth+delta)-q(self.truth-delta))/(2*eps),g[index],places=8)

    def test_common_scale_error_cancels_in_ratio_not_activity(self):
        v,_=ratio_geometry(self.truth,(self.truth*1.2)[None],self.mt,self.mr)
        self.assertAlmostEqual(v['qoi_error'][0],0.,places=12)
        self.assertGreater(v['target_error'][0],0)
        self.assertGreater(v['reference_error'][0],0)
        self.assertAlmostEqual(v['cancellation_fraction'][0],1.,places=12)

    def test_ensemble_ratio_differs_from_mean_image_ratio(self):
        draws=np.stack([self.truth,self.truth.copy()]);draws[1,1,:]*=2
        v,_=ratio_geometry(self.truth,draws,self.mt,self.mr)
        m,_=ratio_geometry(self.truth,draws.mean(0)[None],self.mt,self.mr)
        self.assertNotAlmostEqual(v['qoi_pred'].mean(),m['qoi_pred'][0])
        with self.assertRaises(ValueError):ratio_geometry(self.truth,draws,np.zeros_like(self.mt),self.mr)


class QoiTransportTests(unittest.TestCase):
    def test_affine_transport_telescopes_and_adjoint_is_exact(self):
        import torch
        from scripts.diagnostics.probe_qoi_transport import bridge_probe
        source=torch.tensor([[[[.3,.5]]],[[[.1,.2]]]],dtype=torch.float64)
        target=torch.tensor([[[[.6,.9]]],[[[.4,.8]]]],dtype=torch.float64)
        def field(t,x):return .4*x+.1
        def q(x):return x.flatten(1).sum(1)
        rows,errors,_,_=bridge_probe(field,source,target,q,4)
        import pandas as pd
        f=pd.DataFrame(rows)
        np.testing.assert_allclose(f.groupby('draw_index').adjoint_prediction.sum(),errors,atol=1e-12)
        self.assertGreater(np.abs(f.static_endpoint_prediction-f.exact_increment).max(),.001)

    def test_finite_ratio_transport_retains_taylor_residual(self):
        import torch
        from scripts.diagnostics.probe_qoi_transport import bridge_probe
        source=torch.tensor([[[[1.,1.]]]],dtype=torch.float64)
        target=torch.tensor([[[[2.,1.]]]],dtype=torch.float64)
        def field(t,x):return x*.5
        def q(x):return x[:,0,0,0]/x[:,0,0,1]
        rows,errors,_,_=bridge_probe(field,source,target,q,4)
        self.assertAlmostEqual(sum(r['exact_increment'] for r in rows),errors[0],places=12)
        self.assertGreater(abs(sum(r['adjoint_prediction'] for r in rows)-errors[0]),1e-4)


if __name__=='__main__':unittest.main()
