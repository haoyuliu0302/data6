"""Retrospective sensitivity. Training has no code for classifying a semantic neighbor's side.
Only unconditional curves, local lag transitions and average semantic transition percentile."""
from context_run import C,R,P,ptr,loadlib,settings,ranks
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, json,os,time,sys,hashlib
TUNE=np.array([0,1,2,3,4,6,7,8,13])
# The seventh transformed coordinate is the natural log of noise eta.
LOW=np.array([.12,.025,.015,.16,.1,.005,np.log(.0012),.5,.002])
HIGH=np.array([.88,.94,.95,.84,7.8,.4,np.log(.050),3.,.21])
BLOCK=['spc','pfr','lag','semantic']
SCALES=np.array([.025,.020,.030,.025])
BIN=[slice(0,12),slice(12,24),slice(24,28),slice(28,29)]
ANCHOR=settings('printed',np.array([0]))[0]
def norm(z):
    v=np.asarray(z)[TUNE].copy();v[6]=np.log(v[6])
    return (v-LOW)/(HIGH-LOW)
def vector(x):
    v=ANCHOR.copy();a=LOW+x*(HIGH-LOW);a[6]=np.exp(a[6]);v[TUNE]=a
    return v
def stats(q,sim):
    n,L=q.shape;assert L==12
    # rank 0 denotes an unreported item. A gap in the rank sequence breaks a transition.
    u=np.where(q>0,q,9999);order=u.argsort(1)
    v=np.take_along_axis(u,order,axis=1)
    r,k=np.where((v[:,:-1]<9999)&(v[:,1:]<9999)&(np.diff(v,axis=1)==1))
    a=order[r,k];b=order[r,k+1]
    current=u[r,a]
    lag=[]
    for jump in [-2,-1,1,2]:
        m=a+jump
        available=(m>=0)&(m<12)&(u[r,np.clip(m,0,11)]>current)
        count=available.sum()
        lag.append((available&(m==b)).sum()/count if count else np.nan)
    assert len(sim)==len(q)
    choices=u[r]>current[:,None]
    candidates=choices.sum(1)
    s=sim[r,a];chosen=s[np.arange(len(r)),b]
    win=(choices&(s<chosen[:,None])).sum(1)
    equal=(choices&(s==chosen[:,None])).sum(1)-1
    assert (equal>=0).all()
    ok=candidates>1
    rank=((win[ok]+.5*equal[ok])/(candidates[ok]-1)).mean() if ok.any() else np.nan
    return np.r_[(q>0).mean(0),(q==1).mean(0),lag,rank]
def objective(v,target):
    terms=np.array([np.mean((v[sl]-target[sl])**2) for sl in BIN])/SCALES**2
    return np.r_[terms.mean(),terms]
def study():
    f=dict(np.load(C/'cmr_input.npz'))
    d=dict(np.load(C/'paz_scored.npz'));take=(d['exp']==2)&(d['length']==12)
    X=f['order'][:,:,:12];use=f['actual12']
    assert np.all(use.sum(1)==8)
    assert np.array_equal(f['words'][X[use]],d['X'][take,:12])
    N=len(X);x=X[use].reshape(N,8,12)
    f.update(presented=np.ascontiguousarray(X+1,dtype='int16'),sim=f['matrix'][x[:,:,:,None],x[:,:,None,:]],
             human=d['rank'][take,:12].reshape(N,8,12),matrix=np.ascontiguousarray(f['matrix'],dtype='float32'))
    assert f['human'].shape==x.shape
    fold=np.zeros(N,dtype='int8');rng=np.random.default_rng(628175)
    for m in [0,1]:
        ids=rng.permutation(np.flatnonzero(f['audio']==m))
        fold[ids[::2]]=1
    f['fold']=fold
    return f
def inputs(f,ids,seed):
    x=np.ascontiguousarray(f['presented'][ids])
    sel=f['actual12'][ids]
    return (x,f['matrix'],sel,x[sel],f['sim'][ids].reshape(-1,12,12),np.asarray(seed+ids,dtype='uint64'))
def solve(lib,pack,theta,out=False):
    x,S,sel,presented,sim,seeds=pack
    y=np.zeros((len(x),16,30),dtype='int16')
    g=np.broadcast_to(theta,(len(x),14)).copy()
    rc=lib.group_run(len(x),16,12,len(S),ptr(x),ptr(S),ptr(g),ptr(seeds),0,ptr(y))
    if rc:raise ArithmeticError(rc)
    observed=ranks(presented,y[sel])
    res=stats(observed,sim)
    return (res,observed) if out else res
def run_search(f,mode,test_fold,lib,pool):
    # Only fit to the other half in the same modality. No test outcomes used.
    ids=np.flatnonzero((f['audio']==mode)&(f['fold']!=test_fold))
    target=stats(f['human'][ids].reshape(-1,12),f['sim'][ids].reshape(-1,12,12))
    base=6220000+10000000*(mode*2+test_fold)
    rng=np.random.default_rng(660456+mode*2+test_fold)
    root=norm(ANCHOR);assert (root>=0).all()and(root<=1).all()
    elite=np.repeat(root[None,:],8,axis=0)
    trace=[];bank=[ANCHOR];summary=[];params=[];screen=[];samples=[]
    t0=time.monotonic()
    for j in range(12):
        sample=np.sort(rng.choice(ids,size=128,replace=False))
        pack=inputs(f,sample,base+8192*j)
        # Same target for all screens within this fit. Shared random numbers across candidates.
        w=.18*(.025/.18)**(j/11)
        c=np.stack([root,*elite[:3],elite.mean(0),*rng.random((4,9))])
        a=elite[rng.integers(0,len(elite),39)]
        b=elite[rng.integers(0,len(elite),39)]
        z=np.r_[c,(a*.75+b*.25)+rng.normal(size=a.shape)*w]
        z=np.clip(z,0.,1.)
        candidates=[vector(x) for x in z];candidates[0]=ANCHOR
        scores=np.array(list(pool.map(lambda v:solve(lib,pack,v),candidates)))
        losses=np.array([objective(v,target)for v in scores])
        order=np.argsort(losses[:,0],kind='stable')
        # Undefined lag blocks (no eligible transitions) sort last and are excluded.
        assert np.isfinite(losses[order[:8]]).all()
        screen.append(scores);samples.append(sample)
        elite=z[order[:8]]
        bank.extend([candidates[k]for k in order[:2]])
        for k,p in enumerate(candidates):
            trace.append([mode,test_fold,j,k,*losses[k].tolist(),*p.tolist()])
        print('search',mode,test_fold,j+1,round(time.monotonic()-t0,1),np.round(losses[order[0]],3),flush=True)
    distinct=[]
    for v in bank:
        if not any(np.allclose(v,z,rtol=0,atol=1e-9)for z in distinct):distinct.append(v)
    assert len(distinct)>=5
    packs=[inputs(f,ids,base+200000+32768*r)for r in range(4)]
    sims=np.array(list(pool.map(lambda ab:solve(lib,*ab),[(p,t)for t in distinct for p in packs]))).reshape(len(distinct),4,29).mean(1)
    losses=np.array([objective(v,target)for v in sims])
    order=np.argsort(losses[:,0],kind='stable')
    assert np.isfinite(losses[order[:5]]).all()
    v=P/'verify';v.mkdir(exist_ok=True)
    np.savez_compressed(v/('recal_summary_'+str(mode)+str(test_fold)+'.npz'),target=target,
        screen=np.stack(screen),samples=np.stack(samples),final=sims[order])
    for rank,k in enumerate(order,1):
        summary.append([mode,test_fold,len(ids),rank,int(k==0),*losses[k].tolist(),*distinct[k].tolist()])
        if rank<=5:params.append(distinct[k])
    print('final',mode,test_fold,'train',len(ids),'reranked',len(distinct),'anchor',np.round(losses[0],3),'best',np.round(losses[order[0]],3),flush=True)
    return trace,summary,params
def fit():
    f=study();lib=loadlib()
    labels=json.loads((C/'cmr_center.json').read_bytes())['param_names']
    alltrace=[];allsummary=[];pars=np.zeros((2,2,5,14))
    cols=['objective']+BLOCK+labels
    with ThreadPoolExecutor(max_workers=6)as pool:
        for mode in [0,1]:
            for k in [0,1]:
                detail,summ,params=run_search(f,mode,k,lib,pool)
                pars[mode,k]=params
                alltrace+=detail;allsummary+=summ
    pd.DataFrame(alltrace,columns=['audio','testfold','generation','candidate']+cols).to_csv(R/'recal_screens.csv',index=False)
    pd.DataFrame(allsummary,columns=['audio','testfold','train_n','rank','published']+cols).to_csv(R/'recal_finalists.csv',index=False)
    np.savez_compressed(C/'recal_locked.npz',params=pars,fold=f['fold'])
    print('Locked',hashlib.sha256(pars.tobytes()).hexdigest(),flush=True)
if __name__=='__main__':fit()
