"""Local-only, matched-day LOBSTER level-1 sample QA and aligned quote bars."""
import argparse, collections, csv, gzip, hashlib, io, json, re
from decimal import Decimal
from itertools import zip_longest
from pathlib import Path
from zipfile import ZipFile
from itch_pilot import NS, ntime

def ns(s):
    v=Decimal(s)*NS
    if not v.is_finite() or not 0<=v<86400*NS:raise ValueError("invalid timestamp")
    return int(v.to_integral_value()) # nearest ns; preserves ordering and input ties

def inspect(path,out,start,end):
    match=re.fullmatch(r'LOBSTER_SampleFile_([A-Z]+)_(\d{4}-\d\d-\d\d)_1\.zip',path.name)
    if not match:raise ValueError(f'unrecognized sample filename {path.name}')
    symbol,date=match.groups()
    if not (0<=start<end and (end-start)%(5*NS)==0):raise ValueError('choose aligned bounds')
    cursor={1:start+NS,5:start+5*NS}; bars={1:[],5:[]}; pending={1:[0,0],5:[0,0]}
    counts=collections.Counter(); prev=-1; first=None; quote=None; last=None; halted=False
    with ZipFile(path) as z:
        selected={}
        for n in z.namelist():
            for k in ('message','orderbook'):
                if re.fullmatch(rf'{symbol}_{date}_\d+_\d+_{k}_1\.csv',n.rsplit('/',1)[-1]):
                    if k in selected:raise ValueError('duplicate member')
                    selected[k]=n
        if len(selected)!=2:raise ValueError(f'unmatched message and orderbook in {path.name}')
        with z.open(selected['message']) as mf,z.open(selected['orderbook']) as bf:
            ml=csv.reader(io.TextIOWrapper(mf,encoding='ascii')); bl=csv.reader(io.TextIOWrapper(bf,encoding='ascii'))
            for m,b in zip_longest(ml,bl):
                if m is None or b is None or len(m)!=6 or len(b)!=4:raise ValueError('unpaired or invalid rows')
                t=ns(m[0]); typ=int(m[1]); size=int(m[3]); price=int(m[4]); ask,asize,bid,bsize=map(int,b)
                if t<prev:raise ValueError('nonmonotonic epoch time')
                if first is None:first=t
                counts[typ]+=1
                for step in (1,5):
                    while cursor[step]<=min(t,end):
                        valid=quote is not None and not halted and 0<quote[2]<quote[0] and quote[1]>0 and quote[3]>0
                        age=None if last is None else cursor[step]-last
                        usable=bool(valid and age<=30*NS)
                        bars[step].append((cursor[step],symbol,*(quote or (None,)*4),age,*pending[step],int(usable)))
                        pending[step]=[0,0];cursor[step]+=step*NS
                if typ==7:
                    if price==-1:halted=True
                    elif price==-2:halted=True
                    elif price==-3:halted=False
                    else:raise ValueError('unexpected trading-halt code')
                # The message row is paired with the after-event state. Preserve
                # quote age across trade-only or no-op records.
                if (ask,asize,bid,bsize)!=quote:
                    quote=ask,asize,bid,bsize;last=t
                if start<=t<end and not halted and typ!=7:
                    for step in (1,5):
                        pending[step][0]+=1
                        pending[step][1]+=size if typ in (4,5) else 0
                prev=t
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    return symbol,date,bars,dict(rows=sum(counts.values()),event_counts=dict(counts),first_ns=first,last_ns=prev,input_sha256=digest)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('files',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--start',default='09:30:00'); p.add_argument('--end',default='10:30:00')
    a=p.parse_args(); start,end=ntime(a.start),ntime(a.end)
    parsed=[inspect(path,a.out,start,end) for path in a.files]
    assert len({x[1] for x in parsed})==1 and len({x[0] for x in parsed})==len(parsed)
    data={}
    a.out.mkdir(exist_ok=True,parents=True)
    for step in (1,5):
        timelines=[x[2][step] for x in parsed]
        n=min(map(len,timelines)); aggregate=0
        with (a.out/f'matched-{step}s.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['end_ns','symbol','ask_1e4','ask_size','bid_1e4','bid_size','quote_age_ns','events','printable_noncross_shares','usable'])
            for per in zip(*(l[:n] for l in timelines),strict=True):
                assert len({x[0] for x in per})==1
                aggregate+=all(x[-1] for x in per)
                w.writerows(per)
        data[str(step)]={'aligned_bars':n,'simultaneously_usable':aggregate,'emitted_rows':n*len(parsed)}
    doc=dict(scope='Single-date LOBSTER sample only; no held-out performance',date=parsed[0][1],symbols={x[0]:x[3] for x in parsed},bars=data)
    (a.out/'lobster-audit.json').write_text(json.dumps(doc,indent=2,sort_keys=True)+'\n')
    print(json.dumps(doc))
if __name__=='__main__':main()
