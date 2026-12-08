import sys,unittest
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'python/rhoc/experiments'))
sys.path.insert(0,str(root/'python/rhoc/data'))
import opening_study as s
from open_panel import ofi
class OpeningTests(unittest.TestCase):
    def test_covariance_and_positive_lift(self):
        r=np.random.default_rng(10).normal(size=(60,30))
        cp,(v,D,S,R),_=s.covs(r,.08)
        ref=np.cov(r,rowvar=False)
        np.testing.assert_allclose(cp['sample']-np.diag(r.var(axis=0,ddof=1))*1e-8,ref,atol=1e-14)
        self.assertAlmostEqual(float(np.trace(S)),float(np.trace(R)),places=10)
        for x in cp.values():self.assertGreater(np.linalg.eigvalsh(x).min(),0.)
        relaxed=s.blend(cp['rie'],v,D,S,R,.75)
        self.assertGreaterEqual(np.linalg.eigvalsh(relaxed-cp['rie']).min(),-1e-12)
    def test_hawkes_history_causal(self):
        x=np.arange(100.).reshape(20,5)
        y=x.copy();y[7:]*=0
        np.testing.assert_array_equal(s.history(x,.9)[:8],s.history(y,.9)[:8])
        x0=s.history(x,.9)
        np.testing.assert_allclose(x0[2],.9*.1*x[0]+.1*x[1])
    def test_feasible_optimizer_and_objective(self):
        prev=np.full(30,1/30.)
        cov=np.diag(np.linspace(1.,10.,30))
        w=s.allocation(cov,prev,.15)
        self.assertAlmostEqual(w.sum(),1.,places=8);self.assertGreaterEqual(w.min(),0.); self.assertLessEqual(w.max(),.15)
        self.assertLess(w@cov@w,prev@cov@prev)
    def test_ofi_unchanged_and_queue_flows(self):
        self.assertEqual(ofi((100,20,101,40),(100,20,101,40)),0)
        self.assertEqual(ofi((100,20,101,40),(100,25,101,33)),12)
        self.assertEqual(ofi((100,20,103,40),(101,25,102,33)),-8)
    def test_missing_joint_window_is_not_filled(self):
        p=np.ones((85,30,3))
        p[0,2,0]=float('nan')
        self.assertEqual(list(s.ready({'quote':p},60)),[65,70,75])
        p[71,2,0]=float('nan')
        self.assertIn(70,list(s.ready({'quote':p},60))) # future missing fill cannot alter eligibility
if __name__=='__main__':unittest.main()
