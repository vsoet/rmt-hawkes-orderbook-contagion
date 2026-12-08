"""Replay displayed Nasdaq books into strictly trailing one-second quote/flow bins."""
import argparse,collections,concurrent.futures,hashlib,json,os
from pathlib import Path
import numpy as np
from itch_pilot import Book,frames,u,ntime,NS,stamp

def ofi(old,new):
    b,q,a,s=new; p,r,c,d=old
    return (q if b>=p else 0)-(r if b<=p else 0)-(s if a<=c else 0)+(d if a>=c else 0)
def state(book):
    b,q=book.quote('B');a,s=book.quote('S')
    return (b,q,a,s) if book.status=='T' and b is not None and a is not None and b<a else None

def panel(cfg,day,raw,dst,records=None,source=None):
    p=raw/(day+'.prefix.gz')
    if records is None and not p.exists():raise FileNotFoundError(p)
    symbols=cfg['symbols']; books=[Book() for _ in symbols]; lut={}; ref={s:i for i,s in enumerate(symbols)}
    t0,t1=map(ntime,cfg['opening'])
    n=(t1-t0)//NS; m=len(books); edges=t0+NS*np.arange(1,n+1)
    quote=np.full((n,m,3),np.nan); events=np.zeros((n,m),dtype=np.int32); flow=np.zeros((n,m),dtype=np.int64)
    directional=cfg.get('directional',False)
    keys=('ofi_pos','ofi_neg','ofi_up_count','ofi_down_count','exec_buy','exec_sell')
    extra={k:np.zeros_like(flow) for k in keys} if directional else {}
    step=cfg.get('replay_progress_seconds',0)*NS
    next_log=t0+step
    i=0; timestamps=0; prev=-1; syst=collections.Counter(); state_before=[None]*m
    nrev=0; reached=False; stats={}
    for r in (frames(p,True,stats) if records is None else records):
        t=u(r,5,6); yr=r[:1]
        nrev+=t<prev;prev=t;timestamps+=1
        if yr==b'S':
            syst[chr(r[11])]+=1
        if step and t>=next_log:
            print(f'{day} through {stamp(t)} ET',flush=True)
            next_log+=step
        if yr==b'R':
            name=r[11:19].decode().strip()
            if name in ref:lut[u(r,1,2)]=ref[name]
        while i<n and edges[i]<=t:
            for j,b in enumerate(books):
                z=state(b)
                if z is not None and b.last is not None and edges[i]-b.last<=cfg['quote_max_age_seconds']*NS:
                    quote[i,j]=((z[0]+z[2])/2,(z[2]-z[0])/2,(z[1]+z[3]))
            i+=1
        if t>=t1:
            reached=True
            if not cfg.get('require_market_close') or ('M' in syst):break
            continue
        if yr not in (b'H',b'A',b'F',b'E',b'C',b'X',b'D',b'U'):continue
        j=lut.get(u(r,1,2))
        if j is None:continue
        b=books[j]
        printed=yr==b'E' or (yr==b'C' and r[31:32]==b'Y')
        side=b.order[u(r,11,8)][0] if directional and t>=t0 and printed else None
        b.tick(r,t,False)
        if t>=t0 and 0<=i<n:
            new=state(b); old=state_before[j]
            if new is not None and old is not None:
                delta=ofi(old,new)
                flow[i,j]+=delta
                if directional and delta:
                    sign='pos' if delta>0 else 'neg'
                    count='up' if delta>0 else 'down'
                    extra['ofi_'+sign][i,j]+=abs(delta)
                    extra['ofi_'+count+'_count'][i,j]+=1
            if b.status=='T' and printed:
                events[i,j]+=1
                if directional:
                    extra['exec_buy' if side=='S' else 'exec_sell'][i,j]+=1
            state_before[j]=new
        else:
            state_before[j]=state(b)
    if nrev:raise ValueError(f'{day}: timestamp reversal')
    if source is None:
        with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        size=p.stat().st_size
    else:
        sha=source.digest.hexdigest()
        size=source.pos
    meta=dict(day=day,sha256=sha,symbols=symbols,total_messages=getattr(records,'num_frames',timestamps),completed_seconds=i,
              system=dict(syst),reached_end=reached,bytes=size,eligible=np.isfinite(quote[:,:,0]).sum(axis=0).tolist())
    if (not reached or 'Q' not in syst or (cfg.get('require_market_close') and 'M' not in syst)):
        raise RuntimeError(f'{day}: coverage {i}/{n}, last={stamp(max(0,prev))}, system={dict(syst)}')
    if directional:
        if np.any(extra['ofi_pos']-extra['ofi_neg']!=flow) or np.any(extra['exec_buy']+extra['exec_sell']!=events):
            raise ArithmeticError('directional flow accounting failed')
    temp=dst/(day+'.tmp.npz')
    np.savez_compressed(temp,quote=quote,events=events,ofi=flow,edges=edges,**extra)
    os.replace(temp,dst/(day+'.npz'))
    (dst/(day+'.audit.json')).write_text(json.dumps(meta,sort_keys=True)+'\n')
    return day, min(meta['eligible']), max(meta['eligible'])
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cfg',type=Path,default=Path('configs/free_opening_study.json'))
    p.add_argument('--raw',type=Path,default=Path('data/raw'));p.add_argument('--out',type=Path,default=Path('data/derived/opening'))
    p.add_argument('--workers',type=int,default=6);p.add_argument('--days',nargs='*');p.add_argument('--follow',action='store_true')
    a=p.parse_args(); cfg=json.loads(a.cfg.read_text());a.out.mkdir(parents=True,exist_ok=True)
    days=a.days or cfg['train']+cfg['validation']+cfg['heldout']
    if a.follow:
        import time
        with concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
            waiting=set(days);pending={}
            while waiting or pending:
                for d in sorted(waiting):
                    if (a.out/(d+'.audit.json')).is_file():waiting.remove(d);continue
                    if (a.raw/(d+'.prefix.gz')).is_file():
                        pending[pool.submit(panel,cfg,d,a.raw,a.out)]=d;waiting.remove(d)
                for f in list(pending):
                    if f.done():
                        dd=pending.pop(f)
                        try:print(f.result(),flush=True)
                        except Exception as e:print(dd,str(e),flush=True)
                if waiting or pending:time.sleep(2)
    else:
        with concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
            jobs={pool.submit(panel,cfg,d,a.raw,a.out):d for d in days if not (a.out/(d+'.audit.json')).exists()}
            for f in concurrent.futures.as_completed(jobs):
                try:print(f.result(),flush=True)
                except Exception as e:print(jobs[f],str(e),flush=True)
if __name__=='__main__':main()
