import unittest
import numpy as np
from scipy.optimize import minimize

from desk_benchmark import (METHODS, NS, fit_signals, hedge, panel, paired_bounds,
                            quotes_from_sip, replay, timestamp_ns)
from desk_replay import Quote


def fixture(seed, steps=100):
    rng = np.random.default_rng(seed)
    symbols = ("STOCK1","STOCK2","ETF1","ETF2","ETF3")
    edges = np.arange(steps,dtype=np.int64)*NS+NS
    common = rng.normal(0,.0008,(steps,1))
    mids = 100*np.exp(np.cumsum(common + rng.normal(0,.0003,(steps,5)),axis=0))
    quotes, trades = {}, {}
    for j,s in enumerate(symbols):
        quotes[s] = [(int(t-NS//3),Quote(int(t-NS//3),p-.015,p+.015,1000,1000))
                     for t,p in zip(edges,mids[:,j])]
        trades[s] = [int(t-NS//2+k) for t,m in zip(edges,rng.poisson(3,steps))
                     for k in range(m)]
    return symbols,quotes,trades,edges


class Mechanics(unittest.TestCase):
    def test_nanosecond_edges_and_invalid_publication(self):
        t = timestamp_ns("2023-03-08T14:30:00.000000001Z")
        stream = quotes_from_sip(
            [{"t":"2023-03-08T14:30:00.000000001Z","bp":99,"ap":101,"bs":4,"as":5},
             {"t":"2023-03-08T14:30:00.000000003Z","bp":102,"ap":101,"bs":4,"as":5}],
            shares_per_unit=100)
        self.assertEqual(stream[0][1].ask_shares,500)
        p,c = panel(("A",),{"A":stream},{"A":[t,t+1,t+2]},[t,t+1,t+2,t+3],NS)
        self.assertTrue(np.isnan(p[0,0]))
        np.testing.assert_equal(p[:,0],[np.nan,100,100,np.nan])
        np.testing.assert_equal(c[:,0],[0,1,1,1])

    def test_hawkes_scalar_equivalence(self):
        s,q,t,e = fixture(4)
        _, counts = panel(s,q,t,e,NS)
        sig = fit_signals([counts])
        from desk_benchmark import histories
        x=histories(counts,sig.decay)
        np.testing.assert_allclose(sig.values(counts)[:,-1], x@sig.full.sum(axis=0),
                                   rtol=1e-13,atol=1e-13)

    def test_optimizer_matches_slsqp_for_random_psd(self):
        rng = np.random.default_rng(7)
        for _ in range(40):
            A=rng.normal(size=(5,5))
            C=A@A.T
            w=np.array([.45,.55]); p=-rng.uniform(0,.5,3)
            scale=np.trace(C)/5
            def f(h):
                a=np.r_[w,h]
                return a@C@a/scale+.06*np.sum((h-p)**2)
            h=hedge(C,w,p)
            oracle=minimize(f,np.zeros(3),bounds=[(-.75,0)]*3,
                            constraints={"type":"ineq","fun":lambda z:1.5+z.sum()},
                            method="SLSQP",options={"ftol":1e-13})
            self.assertTrue(oracle.success or oracle.fun-f(h)<1e-8)
            self.assertAlmostEqual(f(h),oracle.fun,places=8)
            self.assertGreaterEqual(h.sum(),-1.5000000001)

    def test_session_friction_is_reconciled_and_causal(self):
        s,q,t,e=fixture(8)
        st,qt,tt,et=fixture(9)
        sig=fit_signals([panel(st,qt,tt,et,NS)[1]])
        metrics,audit=replay(s,q,t,e,sig,stocks=2)
        self.assertEqual(set(metrics),set(METHODS))
        for k in METHODS:
            self.assertEqual(metrics[k]["observations"],8)
            self.assertAlmostEqual(metrics[k]["cost_usd"],sum(r["cost"] for r in audit[k]))
            self.assertEqual(metrics[k]["terminal_unliquidated_shares"],0)
        future = int(e[65])
        newer={sym:[(ns,z if ns < future else Quote(ns,z.bid*1.05,z.ask*1.05,
                                                     z.bid_shares,z.ask_shares))
                    for ns,z in stream] for sym,stream in q.items()}
        _, late = replay(s,newer,t,e,sig,stocks=2)
        for k in METHODS:
            first=lambda a:[x["submitted"] for x in a[k] if x["decision_ns"]<=future]
            self.assertEqual(first(audit),first(late))

    def test_missing_mark_is_a_paired_exclusion(self):
        s,q,t,e=fixture(5)
        model=fit_signals([panel(s,q,t,e,NS)[1]])
        q[s[0]]=[]
        result,_=replay(s,q,t,e,model,stocks=2)
        self.assertIn("excluded",result)

    def test_bootstrap_same_dates_and_insufficient_support(self):
        b=paired_bounds(np.ones(10),np.full(10,.95),block=3,draws=300)
        self.assertAlmostEqual(b["one_sided_95_lower"],.03)
        with self.assertRaises(ValueError):
            paired_bounds(np.ones(3),np.ones(3),block=3)


if __name__ == "__main__":
    unittest.main()
