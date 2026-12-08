"""Contract tests for the optional NumPy extension."""
import unittest

import numpy as np

try:
    import _rhoc_native as native
except ModuleNotFoundError as exc:
    if __name__ == "__main__" or exc.name != "_rhoc_native":
        raise
    raise unittest.SkipTest("optional pybind11 extension not built") from exc
from native_parity import allocate_reference, prox_reference, rie_reference


class BindingsTest(unittest.TestCase):
    def test_zero_copy_contract(self):
        r = native.Rolling40()
        with self.assertRaises(RuntimeError):
            r.covariance()
        for bad in (np.ones(30,dtype=np.float32),np.ones(60)[::2],np.ones((30,1))):
            with self.assertRaises((TypeError,ValueError)):
                r.update(bad)
        with self.assertRaises(ValueError):
            r.update(np.full(30,np.nan))
        first = np.arange(30.0)
        r.update(first)
        r.update(4.*first)
        snapshot = r.covariance()
        first[:] = 0.0
        np.testing.assert_allclose(snapshot,np.outer(np.arange(30.)*3,np.arange(30.)*3)/2)
        snapshot[:] = -1.0
        self.assertGreater(r.covariance()[4,4],0.)

    def test_rolling_and_rie(self):
        rng = np.random.default_rng(172443)
        samples = rng.normal(size=(150,30))*1e-4
        # Stress the linear algebra with an exactly collinear pair and one constant name.
        samples[:,1] = samples[:,0]
        samples[:,2] = 0.
        clean = native.Cleaner()
        for w,r in ((40,native.Rolling40()),(60,native.Rolling60()),(120,native.Rolling120())):
            for s in samples:
                r.update(s)
            expected = np.cov(samples[-w:],rowvar=False)
            S = r.covariance()
            np.testing.assert_allclose(S,expected,atol=1e-20,rtol=0)
            for eta in (.08,.20):
                np.testing.assert_allclose(clean.compute(S,30/w,eta),rie_reference(expected,30/w,eta),
                                           atol=1e-19,rtol=0)

    def test_prox_and_iteration_limit(self):
        rng = np.random.default_rng(15)
        for case in range(20):
            q = rng.normal(size=(40,30))*1e-4
            S = q.T@q
            old = rng.dirichlet([.25]*30) # can put several marked weights over cap
            p = rng.lognormal(-2.,.5,30) if case%2 else np.zeros(30)
            W,k,d = native.allocate(S,old,.15,p,.06,max_iter=80)
            expected,j,res = allocate_reference(S,old,.15,p,.06,max_iter=80)
            np.testing.assert_allclose(W,expected,rtol=0,atol=1e-12)
            self.assertEqual(k,j)
            self.assertAlmostEqual(d,res,places=12)
            self.assertAlmostEqual(W.sum(),1.,places=12)
            self.assertTrue((W>=0.).all() and (W<=.15).all())
        eq = np.full(30,1./30)
        w,n,res = native.allocate(np.eye(30),eq,.15,np.full(30,.1))
        self.assertEqual(n,1)
        self.assertLessEqual(res,1e-9)
        np.testing.assert_allclose(w,eq,rtol=0,atol=1e-15)
        with self.assertRaises(ValueError):
            native.allocate(np.eye(30),eq,.02,np.zeros(30))

    def test_reference_plateau(self):
        r = np.random.default_rng(3821)
        old = np.full(30,1./30)
        y = old+r.uniform(-.5,.5,30)
        np.testing.assert_allclose(prox_reference(y,old,np.ones(30),.15),old)

if __name__ == "__main__":
    unittest.main()
