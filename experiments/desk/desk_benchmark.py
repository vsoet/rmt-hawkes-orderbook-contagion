"""Causal inventory/ETF benchmark. All orders are simulated."""
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
import math
import re
from time import perf_counter_ns

import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy
from sklearn.covariance import LedoitWolf

from desk_replay import Position, Quote, Tape, execute, fractional_es

NS = 10**9
METHODS = ("unhedged", "sample", "lw", "rie", "activity", "weighted",
           "diagonal", "hawkes")


def timestamp_ns(text):
    m = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?Z", text)
    if m is None:
        raise ValueError("expected UTC RFC3339 ending in Z, with <=9 fractional digits")
    d = datetime.fromisoformat(m[1]).replace(tzinfo=timezone.utc)
    return int(d.timestamp()) * NS + int((m[2] or "").ljust(9, "0"))


def quotes_from_sip(records, *, shares_per_unit):
    """Require provider size normalization explicitly; never guess its units."""
    if not isinstance(shares_per_unit, int) or shares_per_unit <= 0:
        raise ValueError("positive integer shares_per_unit required")
    out = []
    for r in records:
        if type(r["bs"]) is not int or type(r["as"]) is not int:
            raise ValueError("non-integer displayed size")
        t = timestamp_ns(r["t"])
        try:
            q = Quote(t, float(r["bp"]), float(r["ap"]),
                      r["bs"] * shares_per_unit, r["as"] * shares_per_unit)
        except ValueError:
            # Keep bad quote time so stale valid quotes are not resurrected.
            q = None
        out.append((t, q))
    if any(a[0] > b[0] for a, b in zip(out, out[1:])):
        raise ValueError("input quote stream must be ordered per symbol")
    return out


def panel(symbols, streams, trade_times, edges, age_ns):
    """Marks use the last publication strictly before edge; bins are [left,right)."""
    if len(symbols) != len(set(symbols)) or list(edges) != sorted(set(edges)):
        raise ValueError("symbols and chronological edges must be unique")
    mid = np.full((len(edges), len(symbols)), np.nan)
    counts = np.zeros_like(mid)
    for col, s in enumerate(symbols):
        quotes = streams[s]
        trades = trade_times[s]
        if any(a > b for a, b in zip(trades, trades[1:])):
            raise ValueError("input trades must be ordered per symbol")
        j, q = 0, None
        for i, edge in enumerate(edges):
            while j < len(quotes) and quotes[j][0] < edge:
                q = quotes[j][1]
                j += 1
            if q is not None and edge - q.time_ns <= age_ns:
                mid[i, col] = q.mid
        bounds = np.searchsorted(trades, edges, side="left")
        counts[1:, col] = np.diff(bounds)
    return mid, counts


def histories(counts, decay):
    x = np.zeros_like(counts, dtype=float)
    for i in range(1, len(x)):
        x[i] = decay * x[i-1] + (1-decay) * counts[i]
    return x


def poisson(x, y, penalty=0.003):
    z = np.c_[np.ones(len(x)), x]
    def obj(w):
        mu = z @ w
        return ((mu - xlogy(y, mu)).mean() + penalty * (w[1:] @ w[1:]),
                z.T @ (1-y/mu) / len(y) + 2*penalty*np.r_[0., w[1:]])
    r = minimize(obj, np.r_[max(y.mean(), 0.01), np.zeros(x.shape[1])],
                 jac=True, method="L-BFGS-B",
                 bounds=[(1e-5, None)]+[(0., None)]*x.shape[1],
                 options={"maxiter": 600, "gtol": 1e-7})
    if not r.success:
        raise RuntimeError(r.message)
    return r.x[1:]


@dataclass(frozen=True)
class Signals:
    decay: float
    full: np.ndarray
    diagonal: np.ndarray
    weighted: np.ndarray
    thresholds: np.ndarray

    def values(self, counts):
        x = histories(counts, self.decay)
        return np.column_stack((x.sum(axis=1), x @ self.weighted,
                                x @ self.diagonal, (x @ self.full.T).sum(axis=1)))


def fit_signals(train, decay=0.90, threshold=0.90):
    if not train or not (0 <= decay < 1 and 0 < threshold < 1):
        raise ValueError("nonempty training data and valid decay/threshold required")
    x = np.vstack([histories(s, decay)[:-1] for s in train])
    y = np.vstack([s[1:] for s in train])
    weighted = poisson(x, y.sum(axis=1))  # independent aggregate objective
    diag = np.array([poisson(x[:, i:i+1], y[:, i])[0] for i in range(y.shape[1])])
    full = np.array([poisson(x, y[:, i]) for i in range(y.shape[1])])
    rho = max(abs(np.linalg.eigvals(full)))
    if rho > .95:
        full *= .95 / rho
    diag = np.minimum(diag, .95)
    base = Signals(decay, full, diag, weighted, np.zeros(4))
    return Signals(decay, full, diag, weighted,
                   np.quantile(np.vstack([base.values(s)[1:] for s in train]), threshold, axis=0))


def estimates(returns, scores, thresholds, eta=.08, strength=.5):
    sd = np.maximum(returns.std(axis=0, ddof=1), 1e-8)
    z = (returns-returns.mean(axis=0))/sd
    sample = z.T@z/(len(z)-1)
    e, v = np.linalg.eigh(sample)
    aspect = z.shape[1] / len(z)
    zc = e + 1j*eta
    m = (1/(e[None,:]-zc[:,None])).mean(axis=1)
    eigen = np.maximum(e,1e-8)/np.maximum(abs(1-aspect-aspect*zc*m)**2,1e-10)
    eigen *= max(e.sum(), 1e-8)/eigen.sum()
    rie = (v*eigen)@v.T
    top = v[:,-1]
    uplift = max(0., float(top@(sample-rie)@top))*strength*np.outer(top,top)
    corr = {"sample":sample, "lw":LedoitWolf().fit(z).covariance_, "rie":rie}
    for j, name in enumerate(METHODS[4:]):
        corr[name] = rie + (uplift if scores[j] > thresholds[j] else 0.)
    return {k:(a+a.T)/2*np.outer(sd,sd) for k,a in corr.items()}


def hedge(cov, w, previous, *, gross=1.5, cap=0.75, ridge=0.06):
    """Enumerate faces of the short-only 3 ETF QP (including active gross cap)."""
    k = len(previous)
    if not 1 <= k <= 3 or cov.shape != (len(w)+k, len(w)+k):
        raise ValueError("expected one to three instruments and a full covariance")
    scale = max(float(np.trace(cov)/len(cov)), 1e-16)
    H = cov[-k:,-k:]/scale + ridge*np.eye(k)
    # z=-h is a positive short exposure. Previous is signed h.
    g = -cov[-k:,:len(w)]@w/scale + ridge*previous
    best, loss = np.zeros(k), 0.
    z0 = -np.linalg.solve(H,g)
    if (z0 >= 0).all() and (z0 <= cap).all() and z0.sum() <= gross:
        return -z0
    for status in product((-1,0,1),repeat=k):  # lower, free, upper
        free, upper = np.flatnonzero(np.array(status)==0), np.flatnonzero(np.array(status)==1)
        z = np.zeros(k); z[upper] = cap
        if z.sum() > gross+1e-10:
            continue
        candidates = [z]
        if len(free):
            inv = np.linalg.inv(H[np.ix_(free,free)])
            x = -inv@(g[free] + H[np.ix_(free,upper)]@z[upper])
            y = z.copy(); y[free] = x; candidates = [y]
            a = inv@np.ones(len(free))
            y = z.copy(); y[free] = x - a * (x.sum()+z.sum()-gross)/a.sum()
            candidates.append(y)
        for y in candidates:
            if (y >= -1e-10).all() and (y <= cap+1e-10).all() and y.sum() <= gross+1e-10:
                v = float(0.5*y@H@y + g@y)
                if v < loss:
                    best, loss = y, v
    return -np.clip(best,0.,cap)


def scores(gross, net):
    if not net:
        raise ValueError("cannot score an empty paired session")
    loss = -np.asarray(net)
    wealth = np.r_[0., np.cumsum(net)]
    return {"observations":len(net), "gross_rms_bp":float(np.sqrt(np.mean(np.square(gross)))),
            "net_rms_bp":float(np.sqrt(np.mean(np.square(net)))),
            "net_bias_bp":float(np.mean(net)), "es95_bp":fractional_es(loss,.95),
            "es99_bp":fractional_es(loss,.99), "es99_effective_n":len(net)*.01,
            "worst_bp":float(loss.max()), "drawdown_bp":float(max(np.maximum.accumulate(wealth)-wealth))}


def replay(symbols, quotes, trades, edges, signals, *, stocks, notional=100000.,
           lookback=60, decision_stride=5, lag_ns=NS, mark_age_ns=3*NS,
           fill_age_ns=NS, friction=None):
    if not 0 < lag_ns < decision_stride*NS:
        raise ValueError("fill time must precede the next decision")
    metrics, audit = {}, {k:[] for k in METHODS}
    fr = {"depth":1., "spread":1., "fee_bps":.10} if friction is None else friction
    mid, count = panel(symbols, quotes, trades, edges, mark_age_ns)
    if len(edges) <= lookback+decision_stride+1 or len(symbols)-stocks < 1:
        raise ValueError("insufficient session")
    ix = list(range(lookback,len(edges)-1,decision_stride))
    ex = [edges[i]+lag_ns for i in ix] + [edges[-1]]
    mark, _ = panel(symbols, quotes, trades, ex, mark_age_ns)
    if not np.isfinite(mark).all() or not np.isfinite(mid[ix[0],:stocks]).all():
        # Fail closed at session level instead of fabricating interval marks.
        return {"excluded":"missing or stale portfolio marks","scheduled":len(ix)}, audit
    hsyms = symbols[stocks:]
    # A quote invalidation cannot be skipped by using a previous valid quote.
    from bisect import bisect_left
    qt = {s:[r[0] for r in quotes[s]] for s in hsyms}
    def at(s, t):
        j = bisect_left(qt[s],t)-1
        if j < 0 or t-qt[s][j] > fill_age_ns:
            return None
        return quotes[s][j][1]
    inventory = np.floor(notional/stocks/mid[ix[0],:stocks]).astype(int)
    sig = signals.values(count)
    ret = np.diff(np.log(mid),axis=0)
    states = {k:[Position() for _ in hsyms] for k in METHODS}
    fees = {k:0. for k in METHODS}
    turnover = {k:0. for k in METHODS}
    totalcost = {k:0. for k in METHODS}
    gret = {k:[] for k in METHODS}
    nret = {k:[] for k in METHODS}
    timing = {k:[] for k in METHODS}
    for j,i in enumerate(ix):
        eligible = np.isfinite(ret[i-lookback:i]).all() and np.isfinite(mid[i]).all()
        started = perf_counter_ns()
        covs = estimates(ret[i-lookback:i], sig[i], signals.thresholds) if eligible else {}
        shared_latency = perf_counter_ns()-started
        for k in METHODS:
            st = states[k]
            before = perf_counter_ns()
            held = np.array([p.shares for p in st])
            submitted = np.zeros(len(hsyms),dtype=int)
            if eligible and k != "unhedged":
                exp = inventory*mid[i,:stocks]/notional
                previous = held*mid[i,stocks:]/notional
                target = np.trunc(hedge(covs[k],exp,previous)*notional/mid[i,stocks:]).astype(int)
                submitted = target-held
            timing[k].append((perf_counter_ns()-before+(shared_latency if k!="unhedged" else 0))/1000.)
            interval_cost = 0.
            for a,s in enumerate(hsyms):
                q = at(s, ex[j])
                f = execute(int(submitted[a]),q,**fr)
                if f.shares:
                    st[a].apply(f,q.mid)
                    turnover[k] += abs(f.shares)*f.price/notional
                    fees[k] += f.fees
                interval_cost += f.cost
                audit[k].append({"symbol":s,"decision_ns":int(edges[i]),"fill_ns":int(ex[j]),
                                 "eligible":bool(eligible),"submitted":int(submitted[a]),
                                 "filled":f.shares,"rejected":f.rejected,"cost":f.cost})
            held_after = np.array([p.shares for p in st])
            gross = float(np.r_[inventory,held_after]@(mark[j+1]-mark[j]))
            if j == len(ix)-1:
                for a,s in enumerate(hsyms):
                    q = at(s,ex[-1]); f = execute(-st[a].shares,q,**fr)
                    if f.shares:
                        st[a].apply(f,q.mid)
                        turnover[k] += abs(f.shares)*f.price/notional
                        fees[k] += f.fees
                    interval_cost += f.cost
                    audit[k].append({"symbol":s,"decision_ns":int(edges[-1]),"fill_ns":int(ex[-1]),
                                     "eligible":True,"submitted":f.shares+f.rejected,
                                     "filled":f.shares,"rejected":f.rejected,"cost":f.cost,"close":True})
            totalcost[k] += interval_cost
            gret[k].append(1e4*gross/notional)
            nret[k].append(1e4*(gross-interval_cost)/notional)
    for k in METHODS:
        a = audit[k]
        requested = sum(abs(x["submitted"]) for x in a)
        filled = sum(abs(x["filled"]) for x in a)
        metrics[k] = scores(gret[k], nret[k]) | {
            "turnover":turnover[k],"cost_usd":totalcost[k],"fees_usd":fees[k],
            "requested":requested,"filled":filled,
            "fill_ratio":filled/requested if requested else None,
            "terminal_unliquidated_shares":sum(abs(x.shares) for x in states[k]),
            "invalid_decisions":sum(not x["eligible"] for x in a)//len(hsyms),
            "decision_us_p50":float(np.quantile(timing[k],.5)),
            "decision_us_p95":float(np.quantile(timing[k],.95)),
            "decision_us_p99":float(np.quantile(timing[k],.99)),
            "net_bp_local":nret[k]}
    return metrics,audit


def paired_bounds(comparator, candidate, *, block=5, draws=10000, seed=20261214):
    diff = .98*np.asarray(comparator,float)-np.asarray(candidate,float)
    if diff.ndim != 1 or len(diff) < 2*block or block < 1 or not np.isfinite(diff).all():
        raise ValueError("insufficient session support for selected block")
    n = len(diff)
    starts = np.random.default_rng(seed).integers(0,n-block+1,(draws,math.ceil(n/block)))
    idx = (starts[:,:,None]+np.arange(block)).reshape(draws,-1)[:,:n]
    means = diff[idx].mean(axis=1)
    return {"n":n,"mean_2pct_margin_bp":float(diff.mean()),
            "one_sided_95_lower":float(np.quantile(means,.05)),
            "block":block,"draws":draws}
