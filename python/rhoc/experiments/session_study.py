"""Causal, aggregate-only replay for the seven no-cost Nasdaq sessions."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import xlogy

try:
    from numba import njit
except ImportError:
    def njit(*, cache):
        return lambda func: func

METHOD_LABEL = {
    "equal": "Equal weight", "sample": "Sample covariance", "lw": "Ledoit–Wolf",
    "mp": "MP clipping", "rie": "Stieltjes RIE", "unsigned": "Unsigned Hawkes + RIE",
    "directional": "Directional Hawkes + RIE", "unmarked": "Unmarked directional + RIE",
    "activity": "Activity + RIE"
}
REGIMES = [
    {"id": "all", "label": "All held-out intervals"},
    {"id": "q1", "label": "Lowest excitation (training Q1)"},
    {"id": "q2", "label": "Lower-mid excitation (training Q2)"},
    {"id": "q3", "label": "Upper-mid excitation (training Q3)"},
    {"id": "q4", "label": "Highest excitation (training Q4)"},
]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", "utf-8")


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def tape(path, select):
    with np.load(path, allow_pickle=False) as f:
        fields = ['quote', 'events', 'ofi_pos', 'ofi_neg', 'ofi_up_count', 'ofi_down_count']
        out = {k: f[k][:, select] for k in fields}
        out['edges'] = f['edges']
    if len(out['edges']) < 2 or not np.all(np.diff(out['edges']) == 10**9):
        raise ValueError(f'Not a one-second panel: {path}')
    for k in fields[1:]:
        if not (np.isfinite(out[k]).all() and np.all(out[k] >= 0)):
            raise ValueError(f'Invalid {k}: {path}')
    return out


def flow_data(t):
    y = np.stack([np.sum(t[k], axis=1) for k in ('events', 'ofi_up_count', 'ofi_down_count')], axis=1)
    m = np.stack([np.sum(t[k], axis=1) for k in ('ofi_pos', 'ofi_neg')], axis=1)
    return y.astype(float), m.astype(float)


def history(x, decay):
    nxt = lfilter([1-decay], [1, -decay], x, axis=0)
    return np.concatenate([np.zeros_like(nxt[:1]), nxt[:-1]]), nxt


def shapes(y, marks, mode, mark_scale, decay):
    if mode == 'unsigned':
        y = y[:, :1]
    x = y
    if mode == 'marked':
        x = np.column_stack([x, np.log1p(marks / mark_scale)])
    prev, nxt = history(x, decay)
    return y, prev, nxt


def seasonal_profile(flow, n):
    """Half-hour training rates, interpolated between band centers."""
    if len({len(y) for y, _ in flow}) != 1:
        raise ValueError('Clock baseline needs equal-length sessions')
    y = np.stack([y[:,:n] for y, _ in flow]).mean(axis=0)
    centers, levels = [], []
    for lo in range(0,len(y),1800):
        hi = min(lo+1800,len(y))
        centers.append((lo+hi-1)*.5)
        levels.append(y[lo:hi].mean(axis=0))
    grid = np.arange(len(y))
    rates = np.stack([np.interp(grid,centers,z) for z in np.array(levels).T],axis=1)
    return np.maximum(rates, .1*np.maximum(y.mean(axis=0),1e-4))


def fit(flow, mode, decay):
    mark_array = np.concatenate([m for _, m in flow])
    mark_scale = np.array([np.median(m[m > 0]) if np.any(m > 0) else 1.0 for m in mark_array.T])
    parts = [shapes(y, m, mode, mark_scale, decay) for y, m in flow]
    Y, h = (np.concatenate([a[i] for a in parts], axis=0) for i in (0, 1))
    scale = np.maximum(h.mean(axis=0), 1.)
    h_scaled = h / scale
    mean_y = np.maximum(Y.mean(axis=0), 1e-4)
    seasonal = seasonal_profile(flow,len(mean_y))
    coef = []
    # Train on count responses. Mark magnitudes are transformed predictors only.
    for j, (n, z) in enumerate(zip(mean_y, Y.T)):
        X = np.column_stack([np.tile(seasonal[:,j]/n,len(parts)), h_scaled])
        def objective(w):
            mu = n * (X @ w)
            return (float(np.mean(mu - xlogy(z, mu)) / n + .001 * np.dot(w[1:], w[1:])),
                    X.T @ (1-z/mu)/len(z) + .002*np.r_[0., w[1:]])
        o = minimize(objective, np.r_[.5, np.full(X.shape[1]-1, .05)], jac=True,
                     method='L-BFGS-B', bounds=[(1e-7, None)]+[(0., None)]*(X.shape[1]-1),
                     options={'maxiter': 1000, 'ftol': 1e-12, 'gtol': 2e-7})
        if not o.success or not np.isfinite(o.fun):
            raise ValueError(f'{mode} count fit failed: {o.message}')
        coef.append(o.x * n)
    coef = np.array(coef)
    intercept = coef[:, 0]
    kernel = coef[:, 1:]/scale
    n = len(intercept)
    rho_original = float(np.max(abs(np.linalg.eigvals(kernel[:,:n]))))
    if rho_original > .95:
        # When capped, keep fitted unconditional anchor evaluated at training history means.
        old = kernel[:, :n].copy()
        kernel[:, :n] *= .95/rho_original
        intercept += ((old-kernel[:, :n]) @ h.mean(axis=0)[:n]) / (seasonal.mean(axis=0)/mean_y)
    rho = float(np.max(abs(np.linalg.eigvals(kernel[:,:n]))))
    return dict(mode=mode, decay=decay, intercept=intercept, kernel=kernel,
                rho=rho, rho_pre_cap=rho_original, mark_scale=mark_scale, means=mean_y, seasonal=seasonal)


def predict(y, m, model):
    obs, h, nxt = shapes(y, m, model['mode'], model['mark_scale'], model['decay'])
    season = model['seasonal']
    if len(season)!=len(y):
        raise ValueError('Fit and evaluation clocks must have the same length')
    baseline = model['intercept']*season/model['means']
    K = model['kernel']
    return obs, baseline+h@K.T, nxt@K.T


def deviance(flows, mod):
    d = []
    for y, m in flows:
        obs, pred, _ = predict(y, m, mod)
        d.append(np.mean(2*(xlogy(obs, obs/pred)-obs+pred), axis=0)/mod['means'])
    return float(np.mean(d))


def excitation(f, mods):
    y, m = f
    unsigned = mods[-1]
    z = []
    for model in mods:
        _, _, x = predict(y, m, model)
        clock = model['seasonal']
        next_clock = np.vstack([clock[1:],clock[-1:]])
        total = x.sum(axis=1)/next_clock.sum(axis=1)
        if x.shape[1] == 3:
            # The execution channel contributes to total pressure. Relative signed side loads
            # give one-sided pressure up to 2x the score of a balanced burst.
            u, d = (x[:,j]/next_clock[:,j] for j in (1,2))
            total *= 1. + np.abs(u-d)/np.maximum(u+d, 1e-12)
        z.append(total)
    _, clock = history(y[:, 0], unsigned['decay'])
    base = unsigned['seasonal'][:,0]
    return np.column_stack([*z, clock/np.r_[base[1:],base[-1:]]])


def market(t, w, eta, signals, crit, lift, stress_cuts):
    quote = t['quote']
    mid = quote[:,:,0]
    valid = np.all(np.isfinite(quote[:,:,:2]) & (quote[:,:,:2] > 0), axis=(1,2))
    # Compare identical 5s clocks across q choices. Data preflight supplies common warmup.
    start = int(t.get('common_start', w))
    intervals = np.arange(start, len(mid)-6, 5)
    inds = intervals[np.lib.stride_tricks.sliding_window_view(valid,start+1)[intervals-start].all(axis=1)]
    result = []
    # Keep batch eigensystems small, memory bounded.
    r = np.diff(np.log(mid), axis=0)
    windows = np.lib.stride_tricks.sliding_window_view(r, w, axis=0).transpose(0,2,1)
    p = len(mid[0])
    for batch in np.array_split(inds, max(1, (len(inds)+255)//256)):
        a = windows[batch-w]
        sd = np.maximum(a.std(axis=1, ddof=1), 1e-8)
        X = (a-a.mean(axis=1)[:,None,:])/sd[:,None,:]
        D = sd[:,:,None]*sd[:,None,:]
        S = np.swapaxes(X,1,2)@X/(w-1)
        ev,V = np.linalg.eigh(S)
        q = p/w
        lo, hi = (1-np.sqrt(q))**2, (1+np.sqrt(q))**2
        mask = (ev>=lo)&(ev<=hi)
        bulk = (ev*mask).sum(axis=1)/np.maximum(1,mask.sum(axis=1))
        clean = np.where(mask,bulk[:,None],ev)
        dx = ev[:,None,:]-ev[:,:,None]
        inverse = 1./(dx*dx+eta*eta)
        m = (dx*inverse).mean(axis=2)+1j*eta*inverse.mean(axis=2)
        rie = np.maximum(ev,1e-8)/np.maximum(np.abs(1-q-q*(ev+1j*eta)*m)**2,1e-10)
        rie *= (ev.sum(1)/rie.sum(1))[:,None]
        emp = S*((w-1)/w)
        mu = np.trace(emp,axis1=1,axis2=2)/p
        emp2 = (emp*emp).sum(axis=(1,2))
        s2 = (X*X).sum(axis=2)
        delta = np.maximum(0.,emp2/p-mu**2)
        beta = np.maximum(0., ((s2*s2).mean(axis=1)-emp2)/(p*w))
        sh = np.minimum(1., beta/np.maximum(delta, 1e-30))
        if (delta==0).any():
            sh[delta==0] = 0.
        lw = (1-sh[:,None,None])*emp + (sh*mu)[:,None,None]*np.eye(p)
        E = V.transpose(0,2,1)
        mp = (V*clean[:,None,:])@E
        R = (V*rie[:,None,:])@E
        sym = lambda B: ((B+B.transpose(0,2,1))*.5 + 1e-8*np.eye(p))*D
        top = V[:,:,-1]
        d = (np.maximum(0.,ev[:,-1]-rie[:,-1])*lift)[:,None,None]*top[:,:,None]*top[:,None,:]*D
        mat = [sym(S), sym(lw), sym(mp), sym(R)]
        mat += [mat[-1]+(signals[batch,j]>crit[j])[:,None,None]*d for j in (2,0,1,3)]
        result.append((batch, np.stack(mat,axis=1), mask.mean(axis=1)))
    if not len(inds):
        raise ValueError('No valid signal windows')
    idx = np.concatenate([x[0] for x in result])
    cov = np.concatenate([x[1] for x in result])
    bulk = np.concatenate([x[2] for x in result])
    regimes = np.searchsorted(stress_cuts, signals[idx,0], side='left')+1
    score = valid[idx+1]&valid[idx+6]
    status = dict(candidate_intervals=len(intervals), eligible_signals=len(idx),
                  missed_fills=int(np.sum(~valid[idx+1])),
                  unscored_after_fill=int(np.sum(valid[idx+1]&~valid[idx+6])),
                  scored_intervals=int(score.sum()))
    return mid, quote[:,:,1]/mid, idx, cov, bulk, regimes, valid, score, status


@njit(cache=True)
def prox(y, old, threshold, cap):
    """Safeguarded piecewise-linear solve for clamped soft-threshold branches."""
    lo = np.min(y-threshold)-cap
    hi = np.max(y+threshold)
    out = old.copy()
    shift = min(hi,max(lo,(np.sum(y)-1.)/y.size))
    for it in range(52):
        tot = 0.
        active = 0
        for j in range(y.size):
            v = y[j]-shift-old[j]
            z = max(0.,v-threshold[j])+min(0.,v+threshold[j])+old[j]
            out[j] = max(0., min(cap, z))
            tot += out[j]
            active += 0.<z<cap and abs(v)>threshold[j]
        if abs(tot-1.)<2e-14:
            break
        if tot>1.:
            lo = shift
        else:
            hi = shift
        if active and it<8:
            nxt = shift+(tot-1.)/active
            shift = nxt if lo<nxt<hi else (lo+hi)*.5
        else:
            shift = (lo+hi)*.5
    return out


@njit(cache=True)
def allocate(cov, old, spreads, cap, lam, maxiter, tol):
    p = len(old)
    scale = max(np.trace(cov)/p,1e-16)
    M = cov/scale
    l2 = .06 if lam < 0. else 0.
    L = max(np.max(np.sum(np.abs(M),axis=1))+l2,1e-9)
    alpha = max(0.,lam)/np.sqrt(5.*scale)/L
    thresh = spreads*alpha
    x = old.copy()
    z = old.copy()
    acc = 1.
    for k in range(maxiter if lam >= 0. else 22):
        w = prox(z-(M@z+l2*(z-old))/L,old,thresh,cap)
        # Adaptive gradient restart keeps acceleration from oscillating at kinks.
        a = (1.+np.sqrt(1.+4.*acc*acc))*.5
        if lam < 0. or np.dot(z-w,w-x)>0.:
            a = 1.
        z = w+(acc-1.)/a*(w-x) if a>1. else w
        acc = a
        change = np.max(np.abs(w-x))
        x = w
        if lam >= 0. and change <= tol:
            break
    fix = prox(x-(M@x+l2*(x-old))/L,old,thresh,cap)
    return x,np.max(np.abs(x-fix)),k+1


@njit(cache=True)
def score_replay(mid, spread, idx, cov, valid, choices, cap, fee, maxiter, tol):
    L,p = len(choices),mid.shape[1]
    eq = np.full(p,1./p)
    out = np.full((L,len(idx),9), np.nan)
    for l in range(L):
        algo = int(choices[l,0])
        pen = choices[l,1]
        held = eq.copy()
        entry = eq.copy()
        entered = False
        for k in range(len(idx)):
            i = idx[k]
            old = eq.copy()
            if entered:
                old = held*mid[i]/entry
                old /= old.sum()
            if algo<0:
                w,res,it = eq,0.,0
            else:
                w,res,it = allocate(cov[k,algo],old,spread[i]+fee,cap,pen,maxiter,tol)
            if not valid[i+1]:
                continue
            fillold = eq
            if entered:
                fillold = held*mid[i+1]/entry
                fillold /= fillold.sum()
            trade = np.abs(w-fillold)
            cost = np.dot(trade,spread[i+1]+fee)
            entry = mid[i+1]
            held = w
            entered = True
            if valid[i+6]:
                gross = np.dot(w,mid[i+6]/entry-1.)
                out[l,k,0] = gross
                out[l,k,1] = gross-cost
                out[l,k,2] = cost
                out[l,k,3] = trade.sum()
                out[l,k,4] = res
                out[l,k,5] = it
                out[l,k,6] = np.max(np.abs(w-old))<=1e-8
                out[l,k,7] = abs(w.sum()-1.)
                out[l,k,8] = pen >= 0. and it >= maxiter
    return out


def metrics(x):
    if len(x) == 0:
        return None
    assert np.isfinite(x).all() and x[:,7].max() < 1e-9
    gross, net, cost, trade, err, iters, no_trade, _, capped = x.T
    n = max(1, int(np.ceil(len(net)*.01)))
    return dict(intervals=len(x), net_rms_bps=float(np.sqrt(np.mean(net*net))*1e4),
                gross_rms_bps=float(np.sqrt(np.mean(gross*gross))*1e4),
                total_cost_bps=float(cost.sum()*1e4), mean_cost_bps=float(cost.mean()*1e4),
                turnover_pct=float(trade.mean()*100), mean_net_bps=float(net.mean()*1e4),
                es_99_bps=float(-np.sort(net)[:n].mean()*1e4), tail_count=n,
                max_proximal_displacement=float(err.max()),
                p95_proximal_displacement=float(np.quantile(err,.95)),
                median_optimizer_iterations=float(np.median(iters)),
                capped_solver_share=float(capped.mean()), no_trade_signal_share=float(no_trade.mean()))


def seed_inputs(data, dd, select):
    return [tape(data/(d+'.npz'),select) for d in dd]


METHOD_INDEX = {k:i for i,k in enumerate(('sample','lw','mp','rie','unsigned','directional','unmarked','activity'))}
METHOD_INDEX['equal'] = -1


def session_worker(arg):
    t, signal, crit, cuts, q, W, policies, config = arg
    mid, spread, idx, cov, bulk, regimes, valid, score, stat = market(
        t,W,config['rie_bandwidth'],signal,crit,config['gate_lift'],cuts)
    choices=np.array([(METHOD_INDEX[m],k) for m,k in policies],dtype=float)
    a=score_replay(mid,spread,idx,cov,valid,choices,config['weight_cap'],
                   config['fee_bps_per_unit_turnover']*1e-4,
                   config['allocation_max_iterations'],config['allocation_displacement_tolerance'])
    if not np.array_equal(np.isfinite(a[:,:,0]),np.broadcast_to(score,a.shape[:2])):
        raise ValueError('Algorithms did not score identical intervals')
    return a[:,score],bulk[score],regimes[score],stat


def score_sessions(jobs, workers):
    if workers==1:
        for arg in jobs:
            yield session_worker(arg)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(session_worker,jobs)


def one_regime(n, v):
    return np.repeat(True, len(v)) if n==0 else v==n


def decorate_frontier(rows):
    for r in rows:
        r["pareto"] = not any(
            z["q"]==r["q"] and z["regime"]==r["regime"] and
            z["turnover_pct"]<=r["turnover_pct"] and z["net_rms_bps"]<=r["net_rms_bps"] and
            (z["turnover_pct"]<r["turnover_pct"] or z["net_rms_bps"]<r["net_rms_bps"])
            for z in rows )


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--config',type=Path,default=Path('configs/session_study.json'))
    a.add_argument('--archive-config',type=Path)
    a.add_argument('--data',type=Path,default=Path('data/derived/session'))
    a.add_argument('--out',type=Path,default=Path('data/derived/session-study'))
    a.add_argument('--workers',type=int,default=3)
    a.add_argument('--supplemental',action='store_true',help='Score later panel dates listed under supplemental in archive config')
    phase=a.add_mutually_exclusive_group()
    phase.add_argument('--freeze-only',action='store_true',help='Fit/freeze training and validation; do not open test panels')
    phase.add_argument('--reuse-frozen',action='store_true',help='Reuse an exact fit freeze after checking its inputs')
    a.add_argument('--pilot',action='store_true',help='Run on explicitly abbreviated fixture, not publishable')
    a=a.parse_args()
    c=json.loads(a.config.read_text())
    archive_path=a.archive_config or a.config.with_name(c['archive_config'])
    archive=json.loads(archive_path.read_text())
    dates=[archive[k] for k in ('train','validation','heldout')]
    assert sum(dates,[])==sorted(set(sum(dates,[]))) and tuple(map(len,dates))==(3,2,2)
    select=np.ones(len(archive['symbols']),dtype=bool)
    for tr in seed_inputs(a.data,dates[0],select):
        select &= (np.isfinite(tr['quote'][:,:,0]).mean(axis=0)>=c['quote_eligibility_floor'])
    p=int(select.sum())
    assert p>=10
    t0 = (9*3600+35*60)*10**9
    t1 = (16*3600)*10**9
    qs=c['q_targets']
    ws={q:int(round(p/q)) for q in qs}
    def load_fold(ds):
        group=seed_inputs(a.data,ds,select)
        for t in group:
            if not a.pilot and (len(t['edges'])!=23100 or t['edges'][0]!=t0+10**9 or t['edges'][-1]!=t1):
                raise ValueError('Replayed panels do not cover exact ET regular-hours study window')
            t['common_start']=max(ws.values())
        return group
    a.out.mkdir(parents=True,exist_ok=True)
    q0=c['primary_q']
    penalties=c['penalties']
    fixed_penalty=c['fixed_diagnostic_penalty']
    main_methods=tuple(METHOD_LABEL.keys())
    vp=[(m,l) for m in main_methods if m!='equal' for l in penalties]
    def prepare(group,signals,q,pol):
        return [(t,s,crit,cut,q,ws[q],pol,c) for t,s in zip(group,signals)]
    signature=dict(config=digest(a.config),archive=digest(archive_path),code=digest(Path(__file__)),
                   panels={day:digest(a.data/(day+'.npz')) for day in dates[0]+dates[1]},
                   selected=select.tolist(),pilot=a.pilot)
    if a.reuse_frozen:
        frozen=json.loads((a.out/'frozen.json').read_text())
        if frozen['input_signature']!=signature:
            raise ValueError('Training, validation inputs or freeze code changed')
        chosen=frozen['policies']
        crit,cut=np.array(frozen['intensity_gates']),np.array(frozen['stress_cuts'])
        models=[{k:(np.array(v) if isinstance(v,list) else v) for k,v in m.items()} for m in frozen['models']]
    else:
        train,val=map(load_fold,dates[:2])
        train_flow=[flow_data(t) for t in train]
        val_flow=[flow_data(t) for t in val]
        models=[]; validation_fit={}
        for mode in ('marked','unmarked','unsigned'):
            cand=[fit(train_flow,mode,d) for d in c['decays']]
            scores=[deviance(val_flow,m) for m in cand]
            models.append(cand[int(np.argmin(scores))])
            validation_fit[mode]=[dict(decay=m['decay'],mean_normalized_poisson_deviance=v) for m,v in zip(cand,scores)]
        train_signal=[excitation(f,models) for f in train_flow]
        val_signal=[excitation(f,models) for f in val_flow]
        rawc=np.concatenate([s[t['common_start']:-6:5] for s,t in zip(train_signal,train)])
        cut=np.quantile(rawc[:,0],[.25,.50,.75])
        crit=np.quantile(rawc,c['gate_quantile'],axis=0)
        print('Fit complete, selecting paired turnover penalties on validation',flush=True)
        validators=list(score_sessions(prepare(val,val_signal,q0,vp),a.workers))
        vscore={m:[] for m in main_methods if m!='equal'}
        for j,(m,l) in enumerate(vp):
            x=np.concatenate([r[0][j] for r in validators])
            vscore[m].append(dict(penalty=l,net_rms_bps=metrics(x)['net_rms_bps']))
        chosen={m:min(v,key=lambda z:(z['net_rms_bps'],z['penalty']))['penalty'] for m,v in vscore.items()}
        frozen=dict(n_symbols=p, dates={'train':dates[0],'validation':dates[1],'heldout':dates[2]},
                    decay_validation=validation_fit, q0=q0, windows_by_q=ws,
                    policies=chosen, validation_policy_grid=vscore, input_signature=signature,
                    models=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in m.items()} for m in models],
                    intensity_gates=crit.tolist(), stress_cuts=cut.tolist(), pilot=a.pilot)
        # Private freeze: fitted parameters and thresholds never go into the browser export.
        dump(a.out/'frozen.json',frozen)
    if a.freeze_only:
        return
    heldout=load_fold(dates[2])
    heldout_signal=[excitation(flow_data(t),models) for t in heldout]
    pmap={}
    pfull=[('equal',0.)]+[(m,l) for m in main_methods if m!='equal' for l in penalties]+[
          (m,-1.) for m in ('sample','lw','mp','rie','directional')]
    for q in qs:
        pmap[q]=pfull if q==q0 else [(m,l) for m in ('rie','directional') for l in penalties]
    arrays_by_q={}; coverage={}
    # One q group at a time avoids concurrent large eigensystem buffers.
    rows=[]
    for q in qs:
        pol=pmap[q]
        r=list(score_sessions(prepare(heldout,heldout_signal,q,pol),a.workers))
        arrays_by_q[q]=r
        a_all=np.concatenate([u[0] for u in r],axis=1)
        bulk_all=np.concatenate([u[1] for u in r])
        rg_all=np.concatenate([u[2] for u in r])
        coverage[str(q)]=[u[3] for u in r]
        for ri, rdesc in enumerate(REGIMES):
            select_rg=one_regime(ri,rg_all)
            if select_rg.sum()<c['min_publish_intervals']:
                continue
            mean_bulk=float(np.mean(bulk_all[select_rg]))
            for j,(m,l) in enumerate(pol):
                if l<0.:
                    continue  # Old quadratic baseline kept in main summary only.
                rows.append(dict(q=q,p_over_t=p/ws[q],penalty=l,method=METHOD_LABEL[m],
                                 regime=rdesc['id'],mp_bulk_fraction=mean_bulk,
                                 **metrics(a_all[j,select_rg])))
        print('Scored q',q,[u[3] for u in r],flush=True)
    decorate_frontier(rows)
    r=arrays_by_q[q0]; pol=pmap[q0]
    main={}
    for j,(m,l) in enumerate(pol):
        k=m if (m=='equal' or l==chosen.get(m)) else (m+'_l2' if l<0. else None)
        if k:
            main[k]=dict(method=METHOD_LABEL[m],
                         penalty=l if l>=0 else None, penalty_type='quadratic' if l<0 else 'spread_L1',
                         daily={d:metrics(v[0][j]) for d,v in zip(dates[2],r)},
                         pooled=metrics(np.concatenate([v[0][j] for v in r])))
    def paired_fixed(penalty):
        comparisons={}
        for m in ('rie','unsigned','directional','unmarked','activity'):
            j=pol.index((m,penalty))
            comparisons[m]=dict(
                pooled=metrics(np.concatenate([v[0][j] for v in r])),
                daily={d:metrics(v[0][j]) for d,v in zip(dates[2],r)},
                top_training_quartile=metrics(np.concatenate([v[0][j,v[2]==4] for v in r])),
                top_training_quartile_daily={d:metrics(v[0][j,v[2]==4]) for d,v in zip(dates[2],r)})
        return comparisons
    fixed=paired_fixed(fixed_penalty)
    score_n=sum(len(u[1]) for u in r)
    stress_counts=np.bincount(np.concatenate([u[2] for u in r]),minlength=5)[1:].tolist()
    hawkes=[dict(model=nm,spectral_radius=m['rho'], pre_cap_spectral_radius=m['rho_pre_cap'])
            for nm,m in zip(('Directional Hawkes','Unmarked directional Hawkes','Unsigned Hawkes'),models)]
    supplementary={}
    if a.supplemental:
        ss=archive['supplemental']
        if not ss or ss!=sorted(set(ss)) or ss[0]<=dates[2][-1]:
            raise ValueError('Supplemental replication must consist wholly of later sessions')
        sx=load_fold(ss)
        es=[excitation(flow_data(t),models) for t in sx]
        pol2=[('equal',0.)]+[(m,chosen[m]) for m in main_methods if m!='equal']+[
            (m,fixed_penalty) for m in ('rie','directional') if chosen[m]!=fixed_penalty]
        rs=list(score_sessions(prepare(sx,es,q0,pol2),a.workers))
        supplementary=dict(dates=ss,coverage=[u[3] for u in rs],fixed_q=q0,results={})
        for j,(m,l) in enumerate(pol2):
            k=m+('_fixed' if m!='equal' and l!=chosen[m] else '')
            supplementary['results'][k]=dict(penalty=l,
                pooled=metrics(np.concatenate([u[0][j] for u in rs])),
                daily={d:metrics(u[0][j]) for d,u in zip(ss,rs)})
        print('Later frozen replication scored',ss,[u[3] for u in rs],flush=True)
    summary=dict(n_symbols=p, session_window_et='09:35–16:00', interval_seconds=5,
                 train_dates=dates[0], validation_dates=dates[1], heldout_dates=dates[2],
                 sample_intervals=score_n, total_high_excitation=stress_counts[-1], stress_counts=stress_counts,
                 primary_q=q0, realized_p_over_t=p/ws[q0], scored_coverage=coverage, selected=main,
                 fixed_spread_penalty=fixed_penalty, fixed_penalty_comparison=fixed,
                 fixed_spread_penalty_one=paired_fixed(1.),
                 hawkes=hawkes, validation_penalties=chosen, pilot=a.pilot,
                 supplementary=supplementary)
    diag=dict(schema_version=1,
              sample=dict(sessions=2,intervals=score_n,interval_seconds=5,window_et='09:35–16:00'),
              regimes=REGIMES, rows=rows, hawkes=hawkes,
              notes=[
                  'Aggregate research outputs only; no order records or timestamped prices.',
                  'L1 multiplier scales signal-time half-spread plus the modeled fixed fee, divided by a five-second risk scale.',
                  'Excitation scores are divided by levels estimated from training half-hour clock bands.',
                  'Excitation quartile cutoffs were frozen on training dates; groups need not be equal in held-out data.',
                  f'Rows with fewer than {c["min_publish_intervals"]} intervals are suppressed.',
                  'Turnover is mean two-sided weight change per five-second scored interval, in percent.',
                  'Spectral radius is a fixed fitted-kernel diagnostic, not a time-varying stress indicator.',
                  'The archive contributes just two held-out dates; five-second outcomes are not independent.'
             ])
    if a.pilot:
        diag['sample']['window_et']='Abbreviated fixture (not empirical validation)'
    dump(a.out/'summary.json',summary)
    dump(a.out/'diagnostics.json',diag)
    print('Finished',score_n,'scored intervals;',stress_counts[-1],'in top training quartile',flush=True)

if __name__ == '__main__':
    main()
