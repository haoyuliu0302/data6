"""Condition on observed prefixes for same-state comparisons. Does the very next choice explain the discrepancy?"""
from chain_extension import *
from scipy.stats import t as T
def compile_paths():
 win=platform.system()=='Windows';src=P/'scripts'/'arrival.cpp';dst=C/('arrival.dll'if win else 'libarrival.so')
 if not dst.exists()or src.stat().st_mtime>dst.stat().st_mtime:
    subprocess.run(['g++','-O3','-std=c++17','-shared']+(['-static-libgcc','-static-libstdc++']if win else ['-fPIC'])+[str(src),'-o',str(dst)],check=True)
 dll=ct.CDLL(str(dst));dll.tails.argtypes=[ct.c_int]*3+[ct.c_uint64]+[ct.c_void_p]*2+[ct.c_double]+[ct.c_void_p]*3;dll.tails.restype=None
 return dll
def cleanrank(r):
 return np.where(r>0,np.argsort(np.argsort(np.where(r>0,r,30000),axis=1),axis=1)+1,0).astype('int32')
def setup(short):
 base='short'if short else 'bridge';phase='extbridge'if short else 'bridge_test'
 batch=list(datasets(short,3 if short else 11,3 if short else 6))
 data=quick(phase)
 assert np.array_equal(np.vstack([v['rank']for v in batch]),data['rank'])
 ids,A,G,D0=norms(short)
 row,i,j,_,h=sc.makepairs(data,A,.7,external=short)
 use=(j-i==1)&h
 return base,phase,batch,data,A,G,row[use],i[use],j[use]
def arrivals(short=False,draws=256,variants=None,file_prefix="arrival_"):
 base,phase,batch,d,A,G,r,i,j=setup(short)
 H={'personal':'TS','overlap':'TS_x','pooled':'pool','pooledInteract':'pool_x'}
 if variants is not None:H=variants
 fits={k:np.load(C/(base+'_'+v+'.npz'))['coef']for k,v in H.items()}
 lib=compile_paths();out=[];start=0
 for pid,b in enumerate(batch):
    rank=b['rank'];n,L=rank.shape;seq=cleanrank(rank)
    at=(r>=start)&(r<start+n);rr=r[at]-start;ii=i[at];jj=j[at];start+=n
    reached=(rank[rr,ii]>0)|(rank[rr,jj]>0)
    rr,ii,jj=[v[reached]for v in (rr,ii,jj)]
    sw=(seq[rr,ii]==0)|((seq[rr,jj]>0)&(seq[rr,jj]<seq[rr,ii]))
    first=np.where(sw,jj,ii);target=np.where(sw,ii,jj)
    step=seq[rr,first];mate=seq[rr,target];K=(seq[rr]>0).sum(1)
    previous=np.where(step==1,-1,(seq[rr]==step[:,None]-1).argmax(1))
    assert (step>=1).all()and ((mate>step)|(mate==0)).all()
    prevbroken=(step>1)&(rank[rr,first]-rank[rr,previous]!=1)
    nxt=(seq[rr]==step[:,None]+1).argmax(1)
    nextbroken=(K>step)&(rank[rr,nxt]-rank[rr,first]!=1)
    tmp=pd.DataFrame(dict(person=pid,step=step,left=K-step,remaining=L-step,immediate=mate==step+1,later=mate>step+1,
          never=mate==0,forward=target>first,prevbroken=prevbroken,nextbroken=nextbroken))
    for mode,par in fits.items():
        p=par[pid];w,t=kernels(b,p,A,G)
        v=np.column_stack([rr,first,target,step,K,previous]).astype('int32')
        pred=np.zeros((len(v),2))
        lib.tails(len(v),L,draws,610501+pid*1297,ptr(w),ptr(t),p[64],ptr(v),ptr(seq),ptr(pred))
        assert pred.min()>=0 and pred.sum(axis=1).max()<=1+1e-8
        if pid<4:
            for u in np.flatnonzero(K>step)[:25]:
                a,jj0,bx=v[u,:3];idx=np.where((seq[a]==0)|(seq[a]>step[u]))[0]
                vals=w[a,jj0,idx]* (t[a,previous[u],idx]if previous[u]>=0 else 1)
                pp=(1-p[64])*vals[idx==bx].sum()/vals.sum()+p[64]/len(idx)
                assert abs(pp-pred[u,0])<1e-9
        for k,u in enumerate(['immediate','later']):tmp[mode+'_'+u]=pred[:,k]
        tmp[mode+'_never']=1.-pred.sum(axis=1)
    out.append(tmp)
 o=pd.concat(out,ignore_index=True)
 print(base,'reached',len(o),'of',len(r),'people',o.person.nunique(),flush=True)
 rows=[]
 for title,take in [('all',o.left>=0),('one_more',o.left>=1),('last',o.left==0),('two_more',o.left>=2),
                   ('early',o.step<=3),('middle',o.step.between(4,7)),('late',o.step>=8),
                   ('direct_clean',(o.left>=1)&~o.nextbroken&~o.prevbroken),('forward',o.forward),('backward',~o.forward)]:
    a=o[take];n=a.person.nunique()
    for m in fits:
        for u in ['immediate','later','never']:
            diff=a[u].astype(float)-a[m+'_'+u];mu=diff.mean()
            score=(diff-mu).groupby(a.person).sum()/len(a)
            se=np.sqrt(score@score*n/(n-1));h=T.ppf(.975,n-1)*se
            rows.append(dict(sample=base,subset=title,model=m,outcome=u,people=n,n=len(a),denominator=len(r),
                  mean_position=a.step.mean(),mean_left=a.left.mean(),obs=a[u].mean(),pred=a[m+'_'+u].mean(),diff=mu,lo=mu-h,hi=mu+h))
 f=pd.DataFrame(rows)
 f.to_csv(R/(file_prefix+base+'.csv'),index=False)
 print(f[(f.model==next(iter(H)))&f.subset.isin(['all','one_more','direct_clean'])][['subset','outcome','n','obs','pred','diff','lo','hi']].round(4).to_string(index=False),flush=True)
if __name__=='__main__':
 arrivals(True);arrivals(False)
