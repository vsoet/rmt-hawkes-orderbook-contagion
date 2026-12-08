"""Unit tests on synthetic fixtures; no market dataset needed."""
import sys, unittest
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0,str(Path(__file__).parent/'python'))
from rhoc.experiments.session_study import allocate, excitation, fit, flow_data, history, market, metrics, prox, score_replay
from rhoc.experiments.opening_study import covs, allocation


def quotes(seed=987,n=300,p=10):
    rng=np.random.default_rng(seed)
    a=np.zeros((n,p,3))
    a[:,:,0]=50*np.exp(np.cumsum(rng.normal(0.,.0005,(n,p)),axis=0))
    a[:,:,1]=.002
    a[:,:,2]=100
    return a


class SessionStudyTests(unittest.TestCase):
    def test_history_and_intraday_denominator_have_no_future_leakage(self):
        self.assertTrue(np.array_equal(history(np.array([0.,4.,0.]),.5)[0], [0.,0.,2.]))
        rng = np.random.default_rng(47)
        y = rng.poisson([3,2,2], (250,3)).astype(float)
        m = rng.gamma(1.,2.,(250,2))
        mods = [fit([(y,m)],mode,.7) for mode in ('marked','unmarked','unsigned')]
        yy,mm = y.copy(),m.copy()
        yy[71:]*=20.; mm[71:]*=20.
        np.testing.assert_array_equal(excitation((y,m),mods)[:71],excitation((yy,mm),mods)[:71])
        self.assertTrue(all(z['rho']<=.9500000001 for z in mods))

    def test_exact_prox_and_no_trade(self):
        rng=np.random.default_rng(47)
        p=6
        old=np.array([.1,.05,.25,.4,.18,.02])
        y = rng.normal(0.,.6,p)
        a = rng.uniform(0.,.1,p)
        w = prox(y,old,a,.5)
        self.assertAlmostEqual(w.sum(),1.,places=11)
        n=2*p
        obj=lambda z: np.dot(z[:p]-y,z[:p]-y)/2.+np.dot(a,z[p:])
        oracle=minimize(obj,np.r_[old,np.zeros(p)],method='SLSQP',
                         constraints=[
                             {'type':'eq','fun':lambda z:z[:p].sum()-1.},
                             {'type':'ineq','fun':lambda z:np.r_[z[p:]-z[:p]+old,z[p:]+z[:p]-old]}],
                         bounds=[(0.,.5)]*p+[(0.,None)]*p,
                         options={'ftol':1e-14})
        self.assertTrue(oracle.success)
        self.assertLess(abs(obj(np.r_[w,abs(w-old)])-oracle.fun), 1e-11)
        w,r,k=allocate(np.eye(p)*1e-7,old,np.ones(p)*.0003,.5,10.,120,1e-8)
        np.testing.assert_allclose(w,old,atol=1e-13)
        self.assertEqual(k,1)
        self.assertEqual(r,0.)

    def test_original_quadratic_comparator_and_stieltjes_match(self):
        a=quotes()
        s=np.zeros((len(a),4))
        mid,_,idx,C,*_=market(dict(quote=a,common_start=60),40,.08,s,np.ones(4),.75,np.ones(3))
        ref=covs(np.diff(np.log(mid),axis=0)[idx[0]-40:idx[0]],.08)[0]
        for j,m in enumerate(('sample','lw','mp','rie')):
            np.testing.assert_allclose(C[0,j],ref[m],atol=1e-18,rtol=1e-10)
            old=np.full(len(ref[m]),1./len(ref[m]))
            w,res,k=allocate(C[0,j],old,np.zeros(len(old)),.25,-1.,120,1e-8)
            np.testing.assert_allclose(w,allocation(ref[m],old,.25),atol=1e-9)
            self.assertEqual(k,22)

    def test_paired_eligibility_for_q_grid_and_signal_clock(self):
        a=quotes()
        a[40:48,:2,:2]=np.nan
        s=np.zeros((len(a),4))
        q0=market(dict(quote=a,common_start=60),40,.08,s,np.ones(4),.75,np.ones(3))
        q1=market(dict(quote=a,common_start=60),60,.08,s,np.ones(4),.75,np.ones(3))
        np.testing.assert_array_equal(q0[2],q1[2])
        i=q0[2][0]; self.assertGreater(i,107)
        # Mid/cost can move between signal and fill without altering the proposed covariance.
        b=a.copy(); b[i+1,0,0]*=1.02; b[i+1,0,1]*=3
        q2=market(dict(quote=b,common_start=60),40,.08,s,np.ones(4),.75,np.ones(3))
        np.testing.assert_array_equal(q0[3][0],q2[3][0])
        z=[]
        for q in (q0,q2):
            mid,spread,idx,cov,_,_,valid,_,_=q
            z.append(score_replay(mid,spread,idx,cov,valid,np.array([[3.,.04]]),.2,.00001,120,1e-8))
        self.assertNotEqual(*[x[0,0,2] for x in z])

    def test_tail_count_and_sign(self):
        a=np.zeros((9001,9))
        a[:91,1]=-.001
        m=metrics(a)
        self.assertEqual(m['tail_count'],91)
        self.assertAlmostEqual(m['es_99_bps'],10.)


if __name__=='__main__':
    unittest.main()
