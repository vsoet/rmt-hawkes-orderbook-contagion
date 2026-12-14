"""Two-stage offline replay: calibrate/freeze, then evaluate locked holdout."""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np

from desk_benchmark import (METHODS, NS, Signals, fit_signals, paired_bounds, panel,
                            quotes_from_sip, replay, timestamp_ns)
from desk_replay import fractional_es

SCENARIOS = {
    "base": (1.,1.,.1,1.),
    "tight": (.5,1.,.1,1.),
    "wide": (2.,1.,.1,1.),
    "delay": (1.,1.,.1,2.),
    "depth": (1.,.25,.1,1.),
    "adverse": (2.,.25,.2,2.),
}


def dump(path, data):
    Path(path).write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n",
                          encoding="utf-8")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {p:sha(Path(__file__).with_name(p)) for p in
            ("desk_replay.py","desk_benchmark.py","desk_run.py")}


def spec(path):
    cfg = load(path)
    if any(len(cfg[x])==0 for x in ("train","validation","holdout")):
        raise ValueError("every chronological split requires sessions")
    grid = [x for k in ("train","validation","holdout") for x in cfg[k]]
    if any(date.fromisoformat(x).isoformat()!=x for x in grid) or grid!=sorted(set(grid)):
        raise ValueError("calendar must be strictly increasing across disjoint splits")
    syms = cfg["symbols"]
    if len(syms)!=len(set(syms)) or not 1<=len(syms)-cfg["stocks"]<=3:
        raise ValueError("require distinct symbols and one to three hedge ETFs")
    if cfg["provenance"] not in ("synthetic", "authorized-local-sip"):
        raise ValueError("label the source")
    if cfg["lookback"]<3 or cfg["steps"]<=cfg["lookback"]+7:
        raise ValueError("insufficient mark grid")
    return cfg


def path_for(root, session):
    return Path(root)/(session+".json")


def get_session(root, key, cfg):
    p=path_for(root,key)
    s=load(p)
    if s["date"]!=key or s["provenance"]!=cfg["provenance"]:
        raise ValueError("session provenance differs from calendar")
    edges = timestamp_ns(s["first_edge"])+NS*np.arange(cfg["steps"],dtype=np.int64)
    from zoneinfo import ZoneInfo
    from datetime import datetime, timezone
    d=datetime.fromtimestamp(int(edges[0])//NS,tz=timezone.utc)
    if cfg["provenance"]=="authorized-local-sip":
        d=d.astimezone(ZoneInfo("America/New_York"))
        if (d.hour,d.minute,d.second)!=(9,30,0) or cfg["steps"]!=1801:
            raise ValueError("authorized US session must cover fixed 09:30–10:00 ET edges")
    if d.date().isoformat()!=key:
        raise ValueError("session time does not match reported date")
    q={x:quotes_from_sip(s["quotes"][x],shares_per_unit=cfg["shares_per_unit"])
       for x in cfg["symbols"]}
    t={x:[timestamp_ns(k) for k in s["trades"][x]] for x in cfg["symbols"]}
    return q,t,edges


def validate_candidate(cfg, root, signal_model):
    vals=[]
    for k in cfg["validation"]:
        q,t,e=get_session(root,k,cfg)
        m,_=replay(cfg["symbols"],q,t,e,signal_model,stocks=cfg["stocks"],lookback=cfg["lookback"])
        if "excluded" in m:
            raise ValueError("development-validation session excluded: "+k)
        vals.append([m[x]["net_rms_bp"] for x in METHODS[4:]])
    # Model selection is symmetric: each activity gate receives equal weight.
    return np.mean(vals,axis=0).tolist()


def freeze(cfgfile, root, manifest):
    cfg=spec(cfgfile)
    tdata=[]
    evidence={}
    for k in cfg["train"]:
        q,t,e=get_session(root,k,cfg)
        m,c=panel(cfg["symbols"],q,t,e,3*NS)
        if not np.isfinite(m[cfg["lookback"]:]).all():
            raise ValueError("development-training session fails coverage: "+k)
        tdata.append(c)
        evidence[k]=sha(path_for(root,k))
    leaderboard=[]
    for decay in (.70,.90,.97):
        for quantile in (.75,.90,.95):
            sig=fit_signals(tdata,decay,quantile)
            vals=validate_candidate(cfg,root,sig)
            leaderboard.append((float(np.mean(vals)),decay,quantile,vals,sig))
    _,decay,quantile,_,obj=min(leaderboard,key=lambda x:x[:3])
    for k in cfg["validation"]:
        evidence[k]=sha(path_for(root,k))
    dump(manifest,{"config_sha256":sha(cfgfile),"source_sha256":source_hashes(),
                   "development_input_sha256":evidence,"decay":decay,"quantile":quantile,
                   "full":obj.full.tolist(),"diagonal":obj.diagonal.tolist(),
                   "weighted":obj.weighted.tolist(),"thresholds":obj.thresholds.tolist(),
                   "validation":[{"mean_bp":a,"decay":b,"quantile":c,"per_gate_bp":d}
                                  for a,b,c,d,_ in leaderboard]})


def run(cfgfile, root, manifest, private_dir):
    cfg=spec(cfgfile)
    m=load(manifest)
    if m["config_sha256"]!=sha(cfgfile) or m["source_sha256"]!=source_hashes():
        raise ValueError("frozen config or code hash mismatch")
    # Enforce the gate before loading holdout observations.
    for k,d in m["development_input_sha256"].items():
        if sha(path_for(root,k))!=d:
            raise ValueError("development data changed after freeze")
    signals=Signals(m["decay"],np.array(m["full"]),np.array(m["diagonal"]),
                    np.array(m["weighted"]),np.array(m["thresholds"]))
    output=Path(private_dir)
    output.mkdir(exist_ok=False,parents=True)
    sessions={scenario:[] for scenario in SCENARIOS}
    missing={}
    checksums={}
    for day in cfg["holdout"]:
        try:
            q,t,e=get_session(root,day,cfg)
            checksums[day]=sha(path_for(root,day))
        except (OSError,ValueError,KeyError) as exc:
            missing[day]=type(exc).__name__
            continue
        audits={}
        for scenario,(spread,depth,fee,delay) in SCENARIOS.items():
            a,b=replay(cfg["symbols"],q,t,e,signals,stocks=cfg["stocks"],
                       notional=cfg.get("notional",100000.),lookback=cfg["lookback"],lag_ns=int(delay*NS),
                       friction={"spread":spread,"depth":depth,"fee_bps":fee})
            if "excluded" not in a:
                sessions[scenario].append((day,a))
            audits[scenario]={"scores":a,"orders":b}
        dump(output/(day+".json"),audits)
    rows={}
    for case,pairs in sessions.items():
        if not pairs:
            continue
        rows[case]={"sessions":len(pairs),"methods":{}}
        for k in METHODS:
            scores=[v[k] for _,v in pairs]
            x=[p for s in scores for p in s["net_bp_local"]]
            rows[case]["methods"][k]={
                "mean_day_net_rms_bp":float(np.mean([s["net_rms_bp"] for s in scores])),
                "pooled_net_rms_bp":float(np.sqrt(np.mean(np.square(x)))),
                "pooled_es99_bp":fractional_es([-a for a in x],.99),
                "es99_mass":len(x)*.01,"total_cost_usd":sum(s["cost_usd"] for s in scores),
                "mean_turnover":float(np.mean([s["turnover"] for s in scores])),
                "nonflat_closes":sum(s["terminal_unliquidated_shares"]>0 for s in scores)}
        rows[case]["2pct_hurdle"]={}
        for k in ("sample","lw","rie","activity","weighted"):
            left=[v[k]["net_rms_bp"] for _,v in pairs]
            right=[v["hawkes"]["net_rms_bp"] for _,v in pairs]
            rows[case]["2pct_hurdle"][k]=[paired_bounds(left,right,block=b)
                                          for b in (3,5,10) if len(left)>=2*b]
    synthetic=cfg["provenance"]=="synthetic"
    status="SYNTHETIC_QA_ONLY" if synthetic else "INCONCLUSIVE"
    # Initial empirical protocol deliberately never auto-promotes: coverage,
    # power, paired-calendar, realized friction and redistribution need review.
    summary={"provenance":cfg["provenance"],"decision":status,
             "expected_holdout_sessions":len(cfg["holdout"]),"unreadable_sessions":len(missing),
             "scenarios":rows,"frozen_config_sha256":m["config_sha256"]}
    dump(output/"summary.json",summary)
    dump(output/"local_inventory.json",{"missing":missing,"holdout_sha256":checksums,
                                       "manifest_sha256":sha(manifest)})
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    ss=parser.add_subparsers(dest="command",required=True)
    for sub in ("freeze","run"):
        p=ss.add_parser(sub)
        for name in ("config","data","manifest"): p.add_argument(name,type=Path)
        if sub=="run": p.add_argument("private_output",type=Path)
    a=parser.parse_args()
    if a.command=="freeze":
        freeze(a.config,a.data,a.manifest)
    else:
        r=run(a.config,a.data,a.manifest,a.private_output)
        print(r["decision"],{k:v["sessions"] for k,v in r["scenarios"].items()})
