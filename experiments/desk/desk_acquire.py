"""Fetch authorized old-session SIP data, training only by default.

No brokerage endpoints or orders. Keep all downloaded files outside Git.
"""
import argparse
from datetime import date, datetime, time, timedelta, timezone
import json
import os
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler
from zoneinfo import ZoneInfo

from desk_run import spec


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def pages(kind, symbols, start, end, request, pause=sleep):
    if kind not in ("quotes","trades"):
        raise ValueError("unsupported resource")
    if end > datetime.now(timezone.utc)-timedelta(minutes=20):
        raise ValueError("only older historical windows are allowed")
    base="https://data.alpaca.markets/v2/stocks/"+kind
    opts={"symbols":",".join(symbols),"start":start.isoformat(),"end":end.isoformat(),
          "limit":10000,"feed":"sip","sort":"asc"}
    seen=set()
    previous={}
    while True:
        pause(.35)  # below the advertised 200/min cap, without parallel calls
        packet=request(base+"?"+urlencode(opts))
        rows=packet.get(kind) or {}
        for sym, items in rows.items():
            if sym not in symbols:
                raise ValueError("unexpected symbol in paginated response")
            for r in items:
                from desk_benchmark import timestamp_ns
                stamp=timestamp_ns(r["t"])
                if sym in previous and stamp<previous[sym]:
                    raise ValueError("non-monotonic provider page")
                previous[sym]=stamp
                yield sym,r
        token=packet.get("next_page_token")
        if not token:
            break
        if token in seen:
            raise ValueError("repeated provider page token")
        seen.add(token)
        opts["page_token"]=token


def fetch(cfg, output, request, *, n=3):
    if cfg["provenance"]!="authorized-local-sip" or not 1<=n<=len(cfg["train"]):
        raise ValueError("training pilot requires an authorized-local-sip config")
    output.mkdir(parents=True,exist_ok=True)
    syms=cfg["symbols"]
    for day in cfg["train"][:n]:
        dst=output/(day+".json")
        if dst.exists():
            raise FileExistsError(dst.name)
        start=datetime.combine(date.fromisoformat(day),time(9,30),ZoneInfo("America/New_York"))
        start=start.astimezone(timezone.utc); end=start+timedelta(minutes=30)
        quotes={s:[] for s in syms}; trades={s:[] for s in syms}
        for s,r in pages("quotes",syms,start-timedelta(seconds=3),end,request):
            quotes[s].append({x:r[x] for x in ("t","bp","ap","bs","as")})
        for s,r in pages("trades",syms,start,end,request):
            trades[s].append(r["t"])
        if not all(quotes.values()) or not all(trades.values()):
            raise ValueError("pilot missing trades or quotes for a configured symbol")
        obj={"date":day,"provenance":cfg["provenance"],
             "first_edge":start.isoformat().replace("+00:00","Z"),
             "quotes":quotes,"trades":trades}
        with dst.open("x",encoding="utf-8") as f:
            json.dump(obj,f,separators=(",",":"),allow_nan=False)


def client():
    token=os.environ.get("APCA_API_KEY_ID")
    secret=os.environ.get("APCA_API_SECRET_KEY")
    if not token or not secret:
        raise SystemExit("Missing local Alpaca data credentials. Do not paste secrets into chat.")
    opener=build_opener(NoRedirect)
    def get(url):
        for attempt in range(4):
            try:
                with opener.open(Request(url,headers={"APCA-API-KEY-ID":token,
                                                       "APCA-API-SECRET-KEY":secret}),timeout=60) as r:
                    return json.load(r)
            except HTTPError as exc:
                if exc.code in (429,500,502,503,504) and attempt<3:
                    sleep(2**(attempt+1))
                    continue
                raise RuntimeError(f"historical data endpoint returned HTTP {exc.code}") from None
    return get


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path); p.add_argument("private_output",type=Path)
    p.add_argument("--training-sessions",type=int,default=3)
    a=p.parse_args()
    fetch(spec(a.config),a.private_output,client(),n=a.training_sessions)
