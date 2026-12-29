"""Challenge the dependence on knowing the later first report and the number recalled.
Use a person's *earlier* lists at the same list position to generate both unknowns."""
from human_chain import *
import search_check as sc
def maker():
 win=platform.system()=='Windows';src=P/'scripts'/'resample.cpp';dst=C/('resample.dll'if win else 'libresample.so')
 if not dst.exists()or src.stat().st_mtime>dst.stat().st_mtime:
    subprocess.run(['g++','-O3','-std=c++17','-shared']+(['-static-libgcc','-static-libstdc++']if win else ['-fPIC'])+[str(src),'-o',str(dst)],check=True)
 m=ct.CDLL(str(dst));m.chain.argtypes=[ct.c_int]*4+[ct.c_uint64]+[ct.c_void_p]*8;m.chain.restype=None
 return m
def datasets(short=False,cut=11,mini=6):
 for label in (['ext1'] if short else ['development','validation']):
    d=quick(label)
    for person in np.unique(d['person']):
        m=d['person']==person
        sessions=np.unique(d['session'][m])
        if sum(sessions<cut)<mini or not sum(sessions>=cut):continue
        tr=m&(d['session']<cut);te=m&~tr
        x=d['X'][te];r=d['rank'][te];tx=d['X'][tr];ty=d['rank'][tr]
        size=int(d['X'].max())+1
        den=np.bincount(tx.ravel(),minlength=size)[x];num=np.bincount(tx.ravel(),weights=(ty>0).ravel(),minlength=size)[x]
        val=logit((num+2)/(den+4));val-=val.mean(axis=1,keepdims=True)
        yield dict(X=x,rank=r,strength=val,L=d['L'][te],training=ty,index=d['L'][tr],
             person=np.full(len(x),person,dtype='int32'),session=d['session'][te],original=np.flatnonzero(te),origin=label,id=person)
def simulate_family(short=False,reps=128,seed=612612):
 batch=list(datasets(short,3 if short else 11,3 if short else 6))
 lib=maker();_,A,G,_=norms(short)
 phase='extbridge' if short else 'bridge_test'
 X=np.vstack([a['X']for a in batch]);n,L=X.shape
 if short:
    np.savez(C/('trials_'+phase+'.npz'),**{f:np.concatenate([a[f]for a in batch])for f in ('X','rank','session')},
           person=np.concatenate([np.full(len(a['X']),i,dtype=np.int32)for i,a in enumerate(batch)]))
 else:assert np.array_equal(X,quick('bridge_test')['X'])
 models=['TS','TS_x','pool','pool_x']if short else []
 rows=[]
 for model in (['TS','TS_x','pool','pool_x','resampled','resample_pool']if short else ['resampled','resample_pool']):
    repl=model.startswith('resam')
    key=('pool'if model=='resample_pool'else 'TS')if repl else model
    pp=np.load(C/(('short_'if short else 'bridge_')+key+'.npz'))
    if short:assert np.array_equal(pp['which'],[u['id']for u in batch])
    ps=pp['coef'];assert len(batch)==len(ps)
    inc=np.zeros((n,L,L),dtype=np.uint16);seq=np.zeros_like(inc)
    start=0;ksum=0;rsum=0
    for i,(d,p) in enumerate(zip(batch,ps)):
        k=len(d['X']);sl=slice(start,start+k);start+=k
        w,t=kernels(d,p,A,G)
        eps=np.full(k,p[64],dtype='float64');paths=np.zeros((1,k,L),dtype='int8')
        if repl:
            rng=np.random.default_rng(seed+23*i)
            draw=np.array([rng.choice(np.flatnonzero(d['index']==l),size=reps)for l in d['L']])
            ref=d['training']
        else:
            draw=np.repeat(np.arange(k)[:,None],reps,axis=1)
            ref=d['rank']
        first=np.ascontiguousarray(np.where(ref>0,ref,9999).argmin(1)[draw],dtype='int8')
        count=np.ascontiguousarray((ref>0).sum(1)[draw],dtype='int8')
        real=(d['rank']>0).sum(1);ksum+=count.sum();rsum+=real.sum()
        lib.chain(k,L,reps,0,seed+9367*i,ptr(w),ptr(t),ptr(eps),ptr(first),ptr(count),ptr(inc[sl]),ptr(seq[sl]),ptr(paths))
        assert np.all(inc[sl].sum((1,2))==(count.astype(int)**2).sum(1))
        assert np.all(seq[sl].sum((1,2))==np.maximum(count.astype(int)-1,0).sum(1))
    assert np.all(inc==inc.transpose(0,2,1))and np.all(seq+seq.transpose(0,2,1)<=inc)
    np.savez(C/('simulation_'+phase+'_'+model+'.npz'),inc=inc,seq=seq,draws=reps)
    rows.append(dict(model=model,lists=n,simulated_mean_K=ksum/n/reps,observed_mean_K=rsum/n))
    print(rows[-1],flush=True)
 pd.DataFrame(rows).to_csv(R/('chain_size_'+phase+'.csv'),index=False)
 if short:sc.test(phase,models+['resampled','resample_pool'])
 else:
    # label separately to preserve the first comparison
    old=sc.R;out=R/'reseed';out.mkdir(exist_ok=True);sc.R=out
    sc.test(phase,['resampled','resample_pool']);sc.R=old
if __name__=='__main__':
 simulate_family(False);simulate_family(True)
