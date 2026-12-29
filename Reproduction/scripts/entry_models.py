"""Entry-side comparison. Identical choice sets and regularization across variants.
Keep an enriched common base versus two equally sized static and available-partner variants.
"""
from arrival import *
from word_pair import coef_record,makepairs
import task_transfer as transfer
import sys
def load_entry():
    win=platform.system()=='Windows';src=P/'scripts'/'entry_core.cpp';dst=C/('entry_core.dll'if win else 'libentry_core.so')
    if not dst.exists()or src.stat().st_mtime>dst.stat().st_mtime:
        subprocess.run(['g++','-O3','-std=c++17','-shared']+(['-static-libgcc','-static-libstdc++']if win else ['-fPIC'])+[str(src),'-o',str(dst)],check=True)
    h=ct.CDLL(str(dst))
    h.entry_choice.argtypes=[ct.c_int]*2+[ct.c_void_p]*7+[ct.c_int];h.entry_choice.restype=ct.c_double
    h.entry_chain.argtypes=[ct.c_int]*4+[ct.c_uint64]+[ct.c_void_p]*9;h.entry_chain.restype=None
    return h
libentry=load_entry()
models=['direction','static','available']
def directed(shortcase):
    return np.load(C/(('ext'if shortcase else 'word')+'_directed.npz'))['F']
def signals(X,A,F):
    rel=A[X[:,:-1],X[:,1:]]>.70
    z=np.zeros_like(X,dtype='float32')
    forward=z.copy();back=z.copy();forward[:,:-1]=rel;back[:,1:]=rel
    fs=rel*F[X[:,:-1],X[:,1:]];bs=rel*F[X[:,1:],X[:,:-1]]
    out=z.copy();inc=z.copy()
    out[:,:-1]+=fs;out[:,1:]+=bs;inc[:,:-1]+=bs;inc[:,1:]+=fs
    return out,inc,forward,back
def expanded(d,pid,A,G,F,train,cut):
    a,b,c,v=features(d,pid,A,G,train,cut)
    ids=(d['person']==pid)&((d['session']<cut)==train)
    X=d['X'][ids];rank=d['rank'][ids];L=X.shape[1]
    ord0=np.where(rank>0,rank,30000).argsort(axis=1);sr=np.take_along_axis(rank,ord0,1)
    row,pos=np.where((np.diff(sr,axis=1)==1)&(sr[:,:-1]>0)&(np.arange(L-1)[None,:]<L-2))
    last=ord0[row,pos];free=(rank[row]==0)|(rank[row]>rank[row,last,None])
    h,j=np.where(free);i=row[h];k=last[h]
    assert np.array_equal(j,c[:,1]-14)and np.array_equal(j[a[:-1]+b],ord0[row,pos+1])
    out,inc,fw,bw=signals(X,A,F);right=fw[i,j];left=bw[i,j]
    nex=right*free[h,np.minimum(L-1,j+1)];prev=left*free[h,np.maximum(0,j-1)]
    ext=np.column_stack([F[X[i,k],X[i,j]],F[X[i,j],X[i,k]],out[i,j],inc[i,j],(j>k)*v[:,8],right,left,nex,prev])
    assert (ext[:,7:9]<=ext[:,5:7]).all()
    # A previously reached partner, excluding the immediately preceding output.
    old=(right-nex+left-prev-v[:,8])>0
    return a,b,c,np.ascontiguousarray(np.column_stack([v,ext]),dtype='float32'),np.maximum.reduceat(old,a[:-1])
def entry_run(z,p,mode,score=False):
    starts,y,idx,v,changed=z
    g=np.zeros(72);q=np.zeros((len(y),6))if score else None
    f=libentry.entry_choice(len(y),mode,ptr(starts),ptr(y),ptr(idx),ptr(v),ptr(p),ptr(g),ptr(q)if score else None,0)
    assert np.isfinite(f)
    if score:np.testing.assert_allclose(f,q[:,0].sum()*np.log(2),rtol=1e-10)
    return f,g,q
def estimate_entry(train,mode,gamma=None,pop=None):
    n=len(train);cols=timefields+semfields if gamma is not None else []
    ix=np.tile(np.arange(72),(n,1));ix[:,cols]=72+np.arange(n*len(cols)).reshape(n,len(cols))
    start=np.zeros((n,72));start[:,64]=.02
    if pop is not None:start[:]=pop
    x0=pack(start,ix);m=len(x0);center=np.zeros(m)
    pen=np.full(m,.75);pen[64]=0.
    sc=1/np.sqrt(np.maximum(1,np.bincount(ix.ravel())));sc[64]*=.075;sc[56:62]*=.55
    if gamma is not None:
        pen[72:]=gamma;center[72:]=x0[72:];sc[72:]*=np.sqrt(20/(20+gamma))
    bounds=[(-20/s,20/s)for s in sc];bounds[64]=(0,.995/sc[64])
    if mode==0:bounds[70]=bounds[71]=(0.,0.)
    def fg(t):
        w=t*sc;p=w[ix];g=np.zeros_like(p);val=0.
        for h,z in enumerate(train):
            f,gr,_=entry_run(z,p[h],mode)
            val+=f;g[h]=gr
        delta=w-center
        return val+.5*(pen*delta)@delta,sc*(np.bincount(ix.ravel(),weights=g.ravel())+pen*delta)
    res=minimize(fg,x0/sc,jac=True,method='L-BFGS-B',bounds=bounds,
                  options=dict(maxiter=500,ftol=1.e-11,gtol=1e-5,maxcor=24))
    assert res.success,res.message
    coef=(res.x*sc)[ix];assert np.max(np.abs(coef))<19
    return coef,dict(nit=res.nit,loss=res.fun,eps=coef[0,64],n=sum(len(z[1])for z in train),
              **{'b'+str(j):coef[0,j]for j in [62,65,66,67,68,69,70,71]})
def choices(test,p,mode,name):
    rows=[]
    for k,(q,pa)in enumerate(zip(test,p)):
        ll,p1,y1,partner,n,direction=entry_run(q,pa,mode,True)[2].T
        for what,mask in [('all',n>0),('remaining',q[-1]),('unchanged',~q[-1])]:
            rows.append(dict(person=k,model=name,scope=what,n=int(mask.sum()),loss=ll[mask].sum()))
    return pd.DataFrame(rows)
def report_choices(table,label):
    out=[]
    for subset,g in table.groupby('scope'):
        v={k:f.sort_values('person')for k,f in g.groupby('model')}
        for name,ref in [('static','direction'),('available','direction'),('available','static')]:
            z=v[name];a=v[ref];n=z.n.to_numpy();assert np.array_equal(n,a.n.to_numpy())
            dd=difference(a.loss.to_numpy()-z.loss.to_numpy(),n)
            out.append(dict(source=label,scope=subset,model=name,base=ref,crossent=z.loss.sum()/n.sum(),base_loss=a.loss.sum()/n.sum(),**dd))
    return pd.DataFrame(out)
def test_gradient(z):
    rng=np.random.default_rng(611269)
    for k in range(3):
        p=rng.normal(size=72,scale=.32);p[64]=.06;h=1e-6
        u=rng.normal(size=len(p));u[64]*=.15
        numeric=(entry_run(z,p+h*u,k)[0]-entry_run(z,p-h*u,k)[0])/(2*h)
        np.testing.assert_allclose(numeric,entry_run(z,p,k)[1]@u,rtol=3e-5,atol=1e-4)
def fit_all(shortcase):
    base='short'if shortcase else 'bridge';_,A,G,_=norms(shortcase);F=directed(shortcase)
    cut=3 if shortcase else 11
    batches=list(datasets(shortcase,cut,3 if shortcase else 6))
    q=pd.read_csv(R/('partial_fit_'+base+'.csv'))
    precision=q[(q.name=='partial_x')&(q.stage=='later')].precision.item()
    tr=[];te=[]
    for phase in (['ext1'] if shortcase else ['development','validation']):
        raw=quick(phase)
        for b in batches:
            if b['origin']!=phase:continue
            tr.append(expanded(raw,b['id'],A,G,F,True,cut))
            te.append(expanded(raw,b['id'],A,G,F,False,cut))
    test_gradient(tr[0])
    print('gradient OK',len(te),'test subjects, precision',precision,flush=True)
    results=[];scored=[]
    for k,name in enumerate(models):
        pop,r0=estimate_entry(tr,k)
        p,r1=estimate_entry(tr,k,precision,pop)
        np.savez(C/(base+'_entry_'+name+'.npz'),coef=p)
        results.extend([dict(model=name,fit='population',**r0),dict(model=name,fit='partial',**r1)])
        pd.DataFrame(results).to_csv(R/('entry_fit_'+base+'.csv'),index=False)
        scored.append(choices(te,p,k,name))
        print(base,name,r1['nit'],round(r1['b70'],4),round(r1['b71'],4),flush=True)
    tbl=report_choices(pd.concat(scored),base)
    tbl.to_csv(R/('entry_score_'+base+'.csv'),index=False)
    print(tbl[['scope','model','base','est','lo','hi']].round(5).to_string(index=False),flush=True)
if __name__=='__main__':
    for sh in ([True,False] if not sys.argv[1:] else [bool(int(sys.argv[1]))]):fit_all(sh)
