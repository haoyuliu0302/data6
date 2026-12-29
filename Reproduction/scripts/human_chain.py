"""Run closed conditional sequences using earlier individual behavior. Test on later true lists.
A simulation is a diagnostic, never a substitute for human data."""
from matched_choice import *
from search_check import test as check_simulation
def obtain():
 win=platform.system()=='Windows';src=P/'scripts'/'chain.cpp';dst=C/('chain.dll'if win else 'libchain.so')
 if not dst.exists()or src.stat().st_mtime>dst.stat().st_mtime:
    subprocess.run(['g++','-O3','-std=c++17','-shared']+(['-static-libgcc','-static-libstdc++']if win else ['-fPIC'])+[str(src),'-o',str(dst)],check=True)
 z=ct.CDLL(str(dst));z.chain.argtypes=[ct.c_int]*4+[ct.c_uint64]+[ct.c_void_p]*8;z.chain.restype=None
 return z
def batches(mode='test',cut=11):
 byperson=[]
 for label in ['development','validation']:
    d=quick(label)
    for who in np.unique(d['person']):
        f=d['person']==who; ss=np.unique(d['session'][f])
        if sum(ss<cut)<6 or not sum(ss>=cut):continue
        tr=f&(d['session']<cut)
        sel=tr if mode=='train' else f&~tr
        z=d['X'][tr];hits=(d['rank'][tr]>0)
        x=d['X'][sel];r=d['rank'][sel]
        num=np.bincount(z.flatten(),weights=hits.flatten(),minlength=864)[x]
        den=np.bincount(z.flatten(),minlength=864)[x]
        if mode=='train':num-=(r>0);den-=1
        strength=logit((num+2.)/(den+4.));strength-=strength.mean(axis=1,keepdims=True)
        byperson.append(dict(X=x,rank=r,session=d['session'][sel],person=np.full(len(x),len(byperson),dtype=np.int32),
            strength=strength,original=np.flatnonzero(sel),origin=label,id=int(who)))
 return byperson
def kernels(batch,p,A,G):
 x=batch['X'];n,L=x.shape
 w=A[x[:,:,None],x[:,None,:]];w[:,np.arange(L),np.arange(L)]=0
 g=G[x[:,:,None],x[:,None,:]]
 ia,va=spline(w,[-.10,0,.05,.14,.30,.50,.70,.85,.95,1.])
 ig,vg=spline(g,[-.3,0,.15,.3,.45,.6,.75,1.])
 va=va.astype('float32').astype(float);vg=vg.astype('float32').astype(float)
 j=np.arange(L);D=j[None,:]-j[:,None];h=abs(D)
 ti=np.searchsorted([1,2,3,5,8,13,24],h)+(D<0)*7
 b=p[14+j]+p[56]*batch['strength'].astype('float32').astype(float)+p[61]*w.max(2).astype('float32').astype(float)
 z=b[:,None,:]+p[ti]+p[38+ia]*(1-va)+p[39+ia]*va+p[48+ig]*(1-vg)+p[49+ig]*vg+p[62]*((h==1)&(w>.70))
 back=(p[57]*(D>0)+p[58]*(D<0))/np.maximum(h,1)+p[59]*w.astype('float32').astype(float)+p[60]*g.astype('float32').astype(float)
 return np.ascontiguousarray(np.exp(z)),np.ascontiguousarray(np.exp(back))
def run_chain(mode,model,reps=96,r=0,seed=612615):
 s=batches(mode);_,A,G,_=norms();lib=obtain()
 pp=np.load(C/('bridge_'+model+'.npz'))['coef'];assert len(pp)==len(s)
 X=np.vstack([a['X']for a in s]);n,L=X.shape
 count=np.zeros((n,L,L),dtype=np.uint16)
 seq=np.zeros_like(count);samples=np.zeros((max(1,r),n,L),dtype='int8')
 start=0
 for i,(batch,p) in enumerate(zip(s,pp)):
    k=len(batch['X']);sl=slice(start,start+k);start+=k
    w,t=kernels(batch,p,A,G)
    who=np.full(k,p[64],dtype='float64')
    rank=batch['rank'];K=(rank>0).sum(1).astype('int8')
    first=np.where(rank>0,rank,999).argmin(1).astype('int8')
    paths=np.zeros((max(r,1),k,L),dtype='int8')
    lib.chain(k,L,reps,r,seed+104729*i,ptr(w),ptr(t),ptr(who),ptr(first),ptr(K),ptr(count[sl]),ptr(seq[sl]),ptr(paths))
    if r:samples[:,sl]=paths
    assert np.all(count[sl].sum((1,2))==K.astype(int)**2*reps)
    assert np.all(seq[sl].sum((1,2))==np.maximum(K.astype(int)-1,0)*reps)
    assert (count[sl][K>0,first[K>0],first[K>0]]==reps).all()
    if r:assert np.all((paths>0).sum(2)==K[None,:])
 phase='bridge_'+mode
 if mode=='test':
    np.savez(C/('trials_'+phase+'.npz'),**{f:np.concatenate([a[f]for a in s])for f in ('X','rank','person','session')})
 np.savez(C/('simulation_'+phase+'_'+model+'.npz'),inc=count,seq=seq,draws=reps)
 if r:np.save(C/('pseudo_'+mode+'_'+model+'.npy'),samples)
 print(mode,model,reps,n,flush=True)
def validate():
 # Same next-choice likelihood as in the implementation for parameter estimation.
 raw=quick('validation');_,A,G,_=norms()
 ss=batches('test')
 pars=np.load(C/'bridge_TS.npz')['coef']
 for i,v in enumerate(ss):
    if v['origin']!='validation':continue
    p=pars[i];xx=features(raw,v['id'],A,G,False);we=soft_obj(xx,p,extra=False)
    w,h=kernels(v,p,A,G);Q=v['rank'];N=Q.shape[1];oo=np.where(Q>0,Q,9999).argsort(1)
    prob=[]
    for l,a in enumerate(oo):
        available=set(range(N));a=a[:(Q[l]>0).sum()]
        for j in range(min(len(a)-1,N-2)):
            here,nxt=a[j],a[j+1];available.remove(here)
            if Q[l,nxt]-Q[l,here]>1:continue
            z=w[l,here,sorted(available)]
            if j>0 and Q[l,here]-Q[l,a[j-1]]==1:z*=h[l,a[j-1],sorted(available)]
            prob+=list(z/z.sum()*(1-p[64])+p[64]/len(z))
    np.testing.assert_allclose(prob,we,rtol=3.e-6,atol=1.e-7);print('Choice kernels verified.',len(we),flush=True)
    return
def main():
 validate()
 models=['pool','pool_x','TS','TS_x']
 for m in models:run_chain('test',m,128)
 check_simulation('bridge_test',models)
if __name__=='__main__':main()
