"""Parity audit on private replays; writes aggregate discrepancies only."""
import argparse
import json
from pathlib import Path

import numpy as np

import _rhoc_native as native


def _prox_breakpoints(y, anchor, band, cap, h):
    # Above-cap anchors always select the downward branch before leaving cap;
    # encode one continuous active interval, with a coincident exit/entry at cap.
    left, right = y-band, y+band
    entry = np.where(anchor > cap, right, left)-cap
    pause = np.where(anchor > cap, right, left)-h
    resume = right-h
    end = right
    points = np.concatenate((entry,pause,resume,end))
    sign = np.repeat((-1,1,-1,1),len(y))
    order = np.argsort(points,kind="stable")
    z = points[order]
    slope = np.cumsum(sign[order])
    sums = len(y)*cap + np.r_[0.,np.cumsum(slope[:-1]*np.diff(z))]
    k = int(np.searchsorted(-sums,-1.,side="left")-1)
    if k < 0:
        t = z[0]
    elif k >= len(z)-1:
        t = z[-1]
    else:
        t = z[k]+(1.-sums[k])/slope[k]
    return np.clip(np.maximum(left-t,np.minimum(right-t,anchor)),0.,cap)


def prox_reference(y, anchor, band, cap):
    return _prox_breakpoints(y, anchor, band, cap, np.clip(anchor,0,cap))


def allocate_reference(cov, old, cap, penalty, lam=.06, tol=1e-9, max_iter=22):
    M = cov/max(np.trace(cov)/len(old),1e-16)
    L = max(np.max(np.sum(np.abs(M),axis=1))+lam,1e-9)
    band = penalty/L
    x = old.copy()
    for j in range(1,max_iter+1):
        next_x = prox_reference(x-(M@x+lam*(x-old))/L,old,band,cap)
        residual = float(L*np.max(np.abs(next_x-x)))
        x = next_x
        if residual <= tol:
            break
    return x,j,residual


def rie_reference(S, q, eta):
    sd = np.sqrt(np.maximum(np.diag(S),1e-16))
    ev, U = np.linalg.eigh(S/sd[None,:]/sd[:,None])
    z = ev + 1j*eta
    m = (1./(ev[None,:]-z[:,None])).mean(axis=1)
    v = np.maximum(ev,1e-8)/np.maximum(abs(1.-q-q*z*m)**2,1e-10)
    v *= ev.sum()/v.sum()
    R = (U*v) @ U.T
    return ((R+R.T)*.5+1e-8*np.eye(len(R)))*np.outer(sd,sd)


def audit(paths, window, eta, stride, cap, fee, l1_strength, session=False, warmup=None):
    if session:
        from rhoc.experiments.session_study import allocate as session_reference
    start = window if warmup is None else warmup
    if start < window:
        raise ValueError("warmup must be at least the rolling window")
    roll_class = getattr(native,f"Rolling{window}")
    cleaner = native.Cleaner()
    zero = np.zeros(native.assets)
    maxima = {key: 0. for key in ("sample_cov_abs","rie_cov_abs","quadratic_weight_abs","l1_weight_abs","constraint_abs")}
    counts = {"covariance_windows":0,"paired_fill_and_mark":0}
    iterations = {"quadratic":[],"l1":[]}
    max_residuals = {"quadratic":0.,"l1":0.}
    for tag in iterations:
        counts[f"{tag}_iteration_mismatches"] = 0
    for path in paths:
        with np.load(path) as tape:
            quote = tape["quote"]
        if quote.ndim!=3 or quote.shape[1]!=native.assets:
            raise ValueError(f"{path.name}: expected 30-name panel")
        mid = quote[:,:,0]
        r = np.diff(np.log(mid),axis=0)
        halfspread = quote[:,:,1]/mid
        roll = roll_class()
        eq = np.full(native.assets,1./native.assets)
        held = {"quadratic":eq.copy(),"l1":eq.copy()}
        entry = None
        valid = np.all(np.isfinite(quote[:,:,:2]) & (quote[:,:,:2] > 0), axis=(1,2))
        for i,row in enumerate(r[:-6],1):
            if not (valid[i-1] and valid[i]):
                roll = roll_class()
                continue
            roll.update(row)
            if roll.size!=window or i<start or (i-start)%stride or not valid[i-start:i+1].all():
                continue
            S = roll.covariance()
            exact = np.cov(r[i-window:i],rowvar=False)
            R = cleaner.compute(S,native.assets/window,eta)
            ref = rie_reference(exact,native.assets/window,eta)
            maxima["sample_cov_abs"]=max(maxima["sample_cov_abs"],float(np.max(abs(S-exact))))
            maxima["rie_cov_abs"]=max(maxima["rie_cov_abs"],float(np.max(abs(R-ref))))
            move = mid[i]/entry if entry is not None else 1.
            fees = halfspread[i]+fee
            linear = l1_strength*fees/np.sqrt(5.*max(np.trace(ref)/native.assets,1e-16))
            for tag, penalty, lam in (("quadratic",zero,.06),("l1",linear,0.)):
                prev = held[tag]*move
                prev/=prev.sum()
                if session:
                    lam_session = -1. if tag=="quadratic" else l1_strength
                    actual,n,residual = native.allocate_session(R,prev,fees,cap,lam_session)
                    expected,_,k = session_reference(ref,prev,fees,cap,lam_session,120,1e-8)
                else:
                    actual,n,residual = native.allocate(R,prev,cap,np.ascontiguousarray(penalty),lam)
                    expected,k,_ = allocate_reference(ref,prev,cap,penalty,lam)
                maxima[f"{tag}_weight_abs"]=max(maxima[f"{tag}_weight_abs"],float(np.max(abs(actual-expected))))
                maxima["constraint_abs"]=max(maxima["constraint_abs"],abs(actual.sum()-1.),float(max(0.,actual.max()-cap,-actual.min())))
                counts[f"{tag}_iteration_mismatches"] += n!=k
                iterations[tag].append(n)
                max_residuals[tag] = max(float(residual),max_residuals[tag])
                if valid[i+1]:
                    held[tag] = expected
            if valid[i+1]:
                entry = mid[i+1]
                counts["paired_fill_and_mark"]+=int(valid[i+6])
            counts["covariance_windows"]+=1
    return dict(n_sessions=len(paths),assets=native.assets,window=window,eta=eta,stride_seconds=stride,
                l1_strength=l1_strength,common_warmup_seconds=start,study_allocator=session,**counts,**maxima,
                steps={k:dict(median=float(np.median(v)),max_residual=max_residuals[k],
                              early_exits=int(np.sum(np.array(v)<(120 if session and k=="l1" else 22)))) for k,v in iterations.items() if v})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panels",type=Path,nargs="+")
    p.add_argument("--window",type=int,choices=(40,60,120),default=60)
    p.add_argument("--eta",type=float,default=.08)
    p.add_argument("--stride",type=int,default=5)
    p.add_argument("--cap",type=float,default=.15)
    p.add_argument("--fixed-fee",type=float,default=1e-5)
    p.add_argument("--l1-strength",type=float,default=1.)
    p.add_argument("--warmup",type=int)
    p.add_argument("--training-panels",type=Path,nargs="+",
                   help="validate the study's training-only universe selection before auditing")
    p.add_argument("--eligibility-floor",type=float,default=.97)
    p.add_argument("--compare-session",action="store_true",
                   help="compare the actual full-session study allocator; add project python/ to PYTHONPATH")
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    if a.training_panels:
        keep = np.ones(native.assets,dtype=bool)
        for path in a.training_panels:
            with np.load(path) as f:
                mid = f["quote"][:,:,0]
                if mid.shape[1] != native.assets:
                    raise SystemExit(f"{path.name}: native implementation requires 30 candidate columns")
                keep &= np.mean(np.isfinite(mid),axis=0)>=a.eligibility_floor
        if not keep.all():
            raise SystemExit(f"study eligibility retained {keep.sum()}/{native.assets}; "
                             "fixed-size native implementation cannot claim study-universe parity")
    result = audit(a.panels,a.window,a.eta,a.stride,a.cap,a.fixed_fee,a.l1_strength,a.compare_session,a.warmup)
    result["training_universe_verified"] = bool(a.training_panels)
    payload = json.dumps(result,indent=2,allow_nan=False)+"\n"
    print(payload,end="")
    if a.out:
        a.out.write_text(payload)
    if not result["covariance_windows"] or max(result["quadratic_weight_abs"],result["l1_weight_abs"])>=1e-12:
        raise SystemExit("native parity target missed")

if __name__=="__main__":
    main()
