"""Generate a deterministic toy quote/trade calendar for smoke testing only."""
from datetime import datetime, timedelta, timezone
import argparse
from pathlib import Path
import numpy as np
from desk_run import dump

SYMS=["STOCK1","STOCK2","ETF1","ETF2","ETF3"]


def generate(output):
    output.mkdir(exist_ok=False,parents=True)
    data=output/"local-input"; data.mkdir()
    dates=[]
    rng=np.random.default_rng(1049)
    for k in range(26):
        start=datetime(2024,1,1,14,30,tzinfo=timezone.utc)+timedelta(days=k)
        day=start.date().isoformat(); dates.append(day)
        steps=101
        common=rng.normal(0,.0005+.0002*(k%3),(steps,1))
        shake=rng.normal(0,.00025,(steps,len(SYMS)))
        mids=100*np.exp(np.cumsum(common+shake,axis=0))
        quotes={}; trades={}
        for j,s in enumerate(SYMS):
            fmt=lambda d:d.isoformat().replace("+00:00","Z")
            quotes[s]=[{"t":fmt(start+timedelta(seconds=i-.25)),
                        "bp":float(mids[i,j]-.01),"ap":float(mids[i,j]+.01),
                        "bs":1000,"as":1000} for i in range(steps)]
            trades[s]=[fmt(start+timedelta(seconds=i-.90,microseconds=h))
                       for i,n in enumerate(rng.poisson(2+k%3,steps)) for h in range(n)]
        dump(data/(day+".json"),{"date":day,"provenance":"synthetic","first_edge":fmt(start),
                                "quotes":quotes,"trades":trades})
    # Synthetic dates intentionally have no exchange-calendar semantics.
    dump(output/"config.json",{"provenance":"synthetic","symbols":SYMS,"stocks":2,
                               "steps":101,"lookback":60,"shares_per_unit":1,
                               "train":dates[:4],"validation":dates[4:6],"holdout":dates[6:]})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    generate(p.parse_args().output)
