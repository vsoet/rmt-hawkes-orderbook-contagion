"""Free Nasdaq opening-window comparison; no execution or public market-series exports."""
import argparse,hashlib,json,itertools
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy
from sklearn.covariance import ledoit_wolf

METHODS=('equal','sample','lw','mp','rie','activity','hawkes')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def sha_block(x):return hashlib.sha256(x.tobytes()).hexdigest()
def covs(ret,eta):
    T,p=ret.shape;q=p/T
    sd=np.maximum(ret.std(0,ddof=1),1e-8)
    X=(ret-ret.mean(0))/sd
    S=X.T@X/(T-1)
    ev,V=np.linalg.eigh(S)
    hi=(1+np.sqrt(q))**2
    lo=(1-np.sqrt(q))**2
    use=(ev>=lo)&(ev<=hi)
    clean=ev.copy()
    if use.any():clean[use]=clean[use].mean()
    z=ev+1j*eta
    m=(1/(ev[None,:]-z[:,None])).mean(1)
    rie=np.maximum(ev,1e-8)/np.maximum(abs(1-q-q*z*m)**2,1e-10)
    rie*=ev.sum()/rie.sum()
    reg=lambda a:(a+a.T)*0.5 + 1e-8*np.eye(p)
    D=np.outer(sd,sd)
    lw,_=ledoit_wolf(X)
    return {k:reg(a)*D for k,a in [('sample',S),('lw',lw),('mp',(V*clean)@V.T),('rie',(V*rie)@V.T)]},(V[:,-1],D,S,(V*rie)@V.T),(lo,hi,float(np.mean(use)))
def blend(R,v,D,raw,base,strength):
    lift=max(0.,float(v@(raw-base)@v))
    return R+strength*lift*np.outer(v,v)*D
def cap_simplex(y,cap):
    lo=y.min()-cap;hi=y.max()
    for _ in range(35):
        z=(lo+hi)*.5
        if np.minimum(cap,np.maximum(0,y-z)).sum()>1:lo=z
        else:hi=z
    return np.clip(y-(lo+hi)*.5,0,cap)
def allocation(cov,prev,cap):
    # Fixed-budget deterministic projected gradient; regularizer is a
    # quadratic turnover proxy, not the realized bid/ask fee model.
    scale=max(float(np.trace(cov)/len(cov)),1e-16)
    M=cov/scale
    lam=.06
    L=max(float(np.linalg.norm(M,ord=np.inf))+lam,1e-9)
    x=prev.copy()
    for _ in range(22):x=cap_simplex(x-(M@x+lam*(x-prev))/L,cap)
    return x
def history(counts,decay):
    state=np.zeros(counts.shape[1]); out=np.empty_like(counts,dtype=float)
    for i,y in enumerate(counts):
        out[i]=state
        state=decay*state+(1-decay)*y
    return out
def fit(train,decay):
    features=np.concatenate([history(x,decay) for x in train])
    y=np.concatenate(train,axis=0)
    X=np.c_[np.ones(len(features)),features]
    F=[]
    for i in range(y.shape[1]):
        z=y[:,i]
        def objective(w):
            mean=X@w
            return (float(np.mean(mean-xlogy(z,mean))+.003*np.dot(w[1:],w[1:])),
                    X.T@(1-z/mean)/len(z)+.006*np.r_[0,w[1:]])
        o=minimize(objective,np.r_[max(z.mean(),.01),np.zeros(y.shape[1])],jac=True,method='L-BFGS-B',
                   bounds=[(1e-5,None)]+[(0.,None)]*y.shape[1],options={'maxiter':600,'gtol':2e-6})
        if not o.success:raise RuntimeError(o.message)
        F.append(o.x)
    F=np.array(F);A=F[:,1:]
    rho=float(max(abs(np.linalg.eigvals(A))))
    if rho>.95:A*=.95/rho
    return F[:,0],A,rho
def signals(tape,model,decay):
    count=tape['events']
    mu,A,_=model; x=history(count,decay)
    raw=np.sum(x,axis=1)
    # Next-bin excess rate after observing the current bin. Parameters are fixed.
    nextx=decay*x+(1-decay)*count
    return np.column_stack((np.sum(nextx,axis=1),np.sum(nextx@A.T,axis=1)))
def load(data,d,select):
    a=np.load(data/(d+'.npz'))
    return {n:(a[n][:,select] if n!='edges' else a[n]) for n in ('quote','events','ofi','edges')}
def ready(tape,W):
    mid=tape['quote'][:,:,0]; valid=np.all(np.isfinite(mid),1)
    for i in range(W, len(mid)-6,5):
        # Eligibility at the signal can depend only on trailing observations.
        if valid[i-W:i+1].all():yield i
def replay(tape,W,eta,model,decay,crit,g,c,which=METHODS):
    m=tape['quote']; p=m.shape[1]; mid=m[:,:,0]; returns=np.diff(np.log(mid),axis=0)
    eq=np.repeat(1/p,p)
    held={a:eq.copy() for a in which}; entry={a:None for a in which}
    measures={a:[] for a in which}; bounds=[]; blocks=[]
    sg=signals(tape,model,decay)
    for i in ready(tape,W):
        estimates,(v,D,S,R),bb=covs(returns[i-W:i],eta)
        for j,k in enumerate(('activity','hawkes')):
            estimates[k]=blend(estimates['rie'],v,D,S,R,g if sg[i,j]>crit[j] else 0.)
        proposals={}
        for a in which:
            # Previous holdings marked only to the signal timestamp.
            if entry[a] is None: mark=eq
            else:
                mark=held[a]*mid[i]/entry[a]
                mark=mark/mark.sum()
            w=eq if a=='equal' else allocation(estimates[a],mark,c['gross_long_only_limit'])
            assert abs(w.sum()-1)<1e-7 and w.min()>=0 and w.max()<=c['gross_long_only_limit']+1e-10
            proposals[a]=w
        if not np.all(np.isfinite(mid[i+1])):continue # failed fill, carry holdings
        eligible=np.all(np.isfinite(mid[i+6]))
        if eligible:bounds.append(bb);blocks.append(i)
        spread=m[i+1,:,1]/mid[i+1]
        for a,w in proposals.items():
            if entry[a] is None: old=eq
            else:
                old=held[a]*mid[i+1]/entry[a]
                old=old/old.sum()
            trade=np.abs(w-old)
            fee=np.dot(trade,spread+c['fixed_fee_bps_per_unit_turnover']*1e-4)
            held[a]=w;entry[a]=mid[i+1]
            if eligible:
                gross=w@(mid[i+6]/mid[i+1]-1)
                measures[a].append((gross,gross-fee,fee,trade.sum(),float(sg[i,1]>crit[1])))
    return {a:np.asarray(v).reshape(-1,5) for a,v in measures.items()},bounds,blocks
def result(x):
    gross,net,cost,trade,flags=x.T
    def es(k):
        n=max(1,int(np.ceil(k*len(net))))
        return -float(np.sort(net)[:n].mean())*1e4,n
    def drawdown():
        wealth=np.r_[1,np.cumprod(1+net)]
        return float(np.max(1-wealth/np.maximum.accumulate(wealth)))*1e4
    e,n=es(.01)
    return dict(intervals=len(net),gross_rms_bps=float(np.sqrt(np.mean(gross*gross))*1e4),
                net_rms_bps=float(np.sqrt(np.mean(net*net))*1e4),mean_net_bps=float(net.mean()*1e4),
                total_cost_bps=float(cost.sum()*1e4),turnover=float(trade.sum()),
                es_99_bps=e,tail_count=n,sequence_drawdown_bps=drawdown(),gated_intervals=int(flags.sum()))
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--config',type=Path,default=Path('configs/free_opening_study.json'))
    a.add_argument('--data',type=Path,default=Path('data/derived/opening'))
    a.add_argument('--out',type=Path,default=Path('data/derived/study'))
    args=a.parse_args();c=json.loads(args.config.read_text());args.out.mkdir(parents=True,exist_ok=True)
    dates=c['train']+c['validation']+c['heldout']; assert dates==sorted(set(dates))
    available={d for d in dates if (args.data/(d+'.audit.json')).is_file() and (args.data/(d+'.npz')).is_file()}
    required={'train':3,'validation':2,'heldout':2}
    folds={k:[d for d in c[k] if d in available] for k in required}
    assert all(len(folds[k])>=v for k,v in required.items()),folds
    select=np.ones(len(c['symbols']),dtype=bool)
    for d in folds['train']:
        q=load(args.data,d,np.ones_like(select))['quote']
        select&=np.mean(np.isfinite(q[:,:,0]),axis=0)>=.97
    symbols=np.array(c['symbols'])[select].tolist()
    assert len(symbols)>=10
    train=[load(args.data,d,select) for d in folds['train']]
    val=[load(args.data,d,select) for d in folds['validation']]
    W=c['primary_window']
    forward={}
    val_grid=[]
    for decay in (.70,.90,.97):
        mod=fit([t['events'] for t in train],decay)
        tv=np.concatenate([signals(x,mod,decay) for x in train],axis=0)
        for q,eta in itertools.product((.75,.90),(.08,.20)):
            crit=np.quantile(tv,q,axis=0)
            # Freeze equal regime intensity quantiles by fold; optimize risk incl. costs.
            v=[replay(t,W,eta,mod,decay,crit,.75,c,('hawkes',))[0]['hawkes'] for t in val]
            x=np.concatenate(v)
            if not len(x):continue
            f=float(np.mean(x[:,1]**2)+np.mean(x[:,2])**2)
            val_grid.append(dict(decay=decay,q=q,eta=eta,objective=f,intervals=len(x)))
            forward[decay,q,eta]=(mod,crit)
    val_grid.sort(key=lambda z:(z['objective'],z['decay'],z['q'],z['eta']))
    best=val_grid[0];decay,q,eta=(best[k] for k in ('decay','q','eta'))
    model,crit=forward[decay,q,eta]
    save(args.out/'frozen.json',dict(config_sha256=digest(args.config),source_sha256=digest(Path(__file__)),symbols=symbols,folds=folds,
         excluded=sorted(set(dates)-available),policy=best,validation_grid=val_grid,rho_pre_cap=model[2],
         rho=float(max(abs(np.linalg.eigvals(model[1])))),mu=model[0].tolist(),branch=model[1].tolist(),thresholds=crit.tolist(),
         training_and_validation_checksums={d:digest(args.data/(d+'.npz')) for d in folds['train']+folds['validation']}))
    print('Frozen from train/validation:',len(symbols),'names',best,flush=True)
    collected={a:[] for a in METHODS}; daily={}; bulk=[]
    for d in folds['heldout']:
        r,b,idx=replay(load(args.data,d,select),W,eta,model,decay,crit,.75,c)
        assert len(idx)>0,d
        daily[d]={a:result(r[a]) for a in r};bulk.extend(b)
        # Require full paired fills and marks for the published opening chain.
        expected=len(range(W, len(load(args.data,d,select)['edges'])-6,5))
        if len(idx)!=expected:print(f'Caution {d}: {len(idx)}/{expected} full mark intervals',flush=True)
        for a in r:collected[a].append(r[a])
        print('scored',d,len(idx),flush=True)
    pooled={a:result(np.concatenate(v)) for a,v in collected.items()}
    regimes={}
    for status,flag in [('calm',0),('high_excitation',1)]:
        regimes[status]={}
        for a,v in collected.items():
            x=np.concatenate(v); x=x[x[:,4]==flag]
            if len(x):regimes[status][a]=result(x)
    P=len(symbols)
    payload=dict(scope='historical Nasdaq-only opening samples; exploratory not a production system or an independently sampled macro study',
         policy=best, n_symbols=P,n_days=len(daily),interval_seconds=5,window=W,
         ratio=P/W, poisson_fit_stability_radius=float(max(abs(np.linalg.eigvals(model[1])))),
         average_mp_bulk_fraction=float(np.mean(np.array(bulk)[:,2])),pooled=pooled,daily=daily,regimes=regimes,
         heldout_checksums={d:digest(args.data/(d+'.npz')) for d in folds['heldout']})
    save(args.out/'summary.json',payload)
    print(json.dumps({a:pooled[a] for a in METHODS},indent=2))
if __name__=='__main__':main()
