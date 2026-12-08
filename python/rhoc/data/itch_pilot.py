"""Bounded Nasdaq Historical TotalView-ITCH 5.0 research pilot.
Read only complete messages. A truncated gzip prefix is accepted solely on explicit opt-in.
Track displayed orders and produce causal quote bars for selected symbols, not a consolidated book.
"""
import argparse, collections, csv, gzip, hashlib, heapq, json, struct, sys
from pathlib import Path

NS=10**9
LENGTHS={b'S':12,b'R':39,b'H':25,b'A':36,b'F':40,b'E':31,b'C':36,b'X':23,b'D':19,b'U':35,b'P':44,b'Q':40,b'B':19}
def u(d,i,n): return int.from_bytes(d[i:i+n],"big")
def ntime(s):
    a=list(map(int,s.split(":")))
    if len(a)!=3 or not 0<=a[0]<24 or any(not 0<=x<60 for x in a[1:]): raise ValueError(s)
    return (a[0]*3600+a[1]*60+a[2])*NS
def stamp(t): return f'{t//NS//3600:02d}:{t//NS//60%60:02d}:{t//NS%60:02d}'
def frames(path,allow,counters):
    with gzip.open(path,"rb") as g:
        while True:
            try:
                h=g.read(2)
                if not h:break
                if len(h)!=2: raise EOFError("partial header")
                size=u(h,0,2)
                if not 11<=size<=512:raise ValueError(f"invalid ITCH frame length {size}")
                rec=g.read(size)
                if len(rec)!=size:raise EOFError("partial record")
            except EOFError:
                if not allow:raise
                counters["incomplete_gzip_prefix"]=True
                break
            if rec[:1] in LENGTHS and size!=LENGTHS[rec[:1]]:
                raise ValueError(f"wrong frame length {rec[:1]!r}: {size}")
            yield rec
class Book:
    def __init__(self):
        self.order={}
        self.qty={'B':{},'S':{}}
        self.heap={'B':[],'S':[]}
        self.stats=collections.Counter()
        self.status=None
        self.last=None
        self.events=0
        self.printable_qty=0
    def adjust(self,side,price,delta):
        q=self.qty[side]
        old=q.get(price,0)
        new=old+delta
        if new<0: raise ValueError("negative price-level depth")
        if new==0:
            q.pop(price,None)
        else:
            q[price]=new
            if not old:heapq.heappush(self.heap[side],-price if side=='B' else price)
    def add(self,key,side,qty,price):
        if key in self.order or side not in self.qty or qty<=0 or price<=0:raise ValueError("invalid add")
        self.order[key]=(side,qty,price)
        self.adjust(side,price,qty)
    def take(self,key,n=None):
        if key not in self.order: raise ValueError("unknown order reference")
        side,old,price=self.order[key]
        n=old if n is None else n
        if not 0<n<=old: raise ValueError("invalid size reduction")
        self.adjust(side,price,-n)
        if old==n:del self.order[key]
        else:self.order[key]=(side,old-n,price)
        return side
    def quote(self,side):
        heap=self.heap[side]; lev=self.qty[side]
        sign=-1 if side=='B' else 1
        while heap and heap[0]*sign not in lev:heapq.heappop(heap)
        if not heap:return (None,None)
        p=heap[0]*sign
        return p,lev[p]
    def tick(self,r,t,active):
        typ=r[:1];key=u(r,11,8)
        self.stats[typ.decode()]+=1
        if typ==b'H':self.status=chr(r[19])
        elif typ in (b'A',b'F'):self.add(key,chr(r[19]),u(r,20,4),u(r,32,4))
        elif typ in (b'E',b'C',b'X'):
            qty=u(r,19,4);self.take(key,qty)
            if active and typ in (b'E',b'C') and (typ!=b'C' or r[31:32]==b'Y'):self.printable_qty+=qty
        elif typ==b'D':self.take(key)
        elif typ==b'U':self.add(u(r,19,8), self.take(key),u(r,27,4),u(r,31,4))
        elif typ==b'P' and active:self.printable_qty+=u(r,20,4)
        if typ in (b'A',b'F',b'E',b'C',b'X',b'D',b'U'):
            self.last=t
        if active:self.events+=1
def pilot(path,symbols,start,stop,allow,out):
    counts=collections.Counter(); codes={}; books={s:Book() for s in symbols}
    info={"framed_messages":0,"first_exchange_time":None,"last_exchange_time":None,"incomplete_gzip_prefix":False,"hit_time_bound":False}
    borders=[start+NS,start+5*NS]; intervals=(1,5)
    coverage={str(x):collections.Counter() for x in intervals}
    rows=[[],[]]
    prev=-1
    accum=[{s:[0,0] for s in symbols} for _ in intervals]
    last={s:[0,0] for s in symbols}
    for rec in frames(path,allow,info):
        typ=rec[:1];t=u(rec,5,6);loc=u(rec,1,2)
        if t>=24*3600*NS:raise ValueError("invalid time")
        info["timestamp_reversals"]=info.get("timestamp_reversals",0)+int(t<prev)
        prev=t
        if info["first_exchange_time"] is None:info["first_exchange_time"]=stamp(t)
        info["last_exchange_time"]=stamp(t);info["framed_messages"]+=1
        if typ==b'S':counts["System:"+chr(rec[11])]+=1
        if typ==b'R':
            sym=rec[11:19].decode().strip()
            if sym in books:codes[loc]=sym
        for ix,step in enumerate(intervals):
            while borders[ix]<=min(t,stop):
                both=True
                for s,b in books.items():
                    bid,bidq=b.quote('B'); ask,askq=b.quote('S')
                    usable=b.status=='T' and bid is not None and ask is not None and bid<ask
                    coverage[str(step)][s]+=int(usable)
                    both &= usable
                    rows[ix].append((borders[ix],s,bid,ask,bidq,askq,b.status,None if b.last is None else borders[ix]-b.last,*accum[ix][s],int(usable)))
                    accum[ix][s]=[0,0]
                coverage[str(step)]["all_symbols_usable"]+=int(both)
                borders[ix]+=step*NS
        if t>=stop:
            info["hit_time_bound"]=True;break
        sym=codes.get(loc)
        if sym is not None and typ in LENGTHS and typ not in (b'S',b'R'):
            b=books[sym];prior=(b.events,b.printable_qty)
            b.tick(rec,t,start<=t<stop)
            for ix in (0,1):
                for j,v in enumerate((b.events,b.printable_qty)):
                    accum[ix][sym][j]+=v-prior[j]
    if info.get("timestamp_reversals",0):raise ValueError("nonmonotonic ITCH event time; causal bars withheld")
    out.mkdir(parents=True,exist_ok=True)
    for i,step in enumerate(intervals):
        with (out/f'quotes-{step}s.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f)
            w.writerow(['end_ns','symbol','bid_1e4','ask_1e4','bid_depth','ask_depth','trading_state','quote_age_ns','events','visible_and_hidden_printable_qty','usable'])
            w.writerows(rows[i])
    with path.open('rb') as ff:
        digest=hashlib.file_digest(ff,'sha256').hexdigest()
    info.update(symbols={s:{"directory_seen":s in codes.values(),"message_counts":dict(b.stats),
                          "in_window_events":b.events,"in_window_printable_qty":b.printable_qty} for s,b in books.items()},
                input_compressed_bytes=path.stat().st_size,input_sha256=digest,system_events=dict(counts),
                bounds=[stamp(start),stamp(stop)],complete_bars={str(x):len(rows[i])//len(symbols) for i,x in enumerate(intervals)},
                quote_coverage={k:dict(v) for k,v in coverage.items()},
                scope="Single Nasdaq venue; development only; no train/validation/test or strategy results.")
    (out/'pilot-audit.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')
    return info
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--symbols",nargs="+",default=["AAPL","MSFT","AMZN","SPY","QQQ","IWM"])
    p.add_argument("--start",default="09:30:00");p.add_argument("--end",default="09:35:00")
    p.add_argument("--allow-prefix",action="store_true")
    a=p.parse_args()
    if len(set(a.symbols))!=len(a.symbols) or ntime(a.start)>=ntime(a.end):p.error("bad bounds or duplicate symbols")
    print(json.dumps(pilot(a.file,a.symbols,ntime(a.start),ntime(a.end),a.allow_prefix,a.out)))
