"""Transfer the frozen participant weight functions from immediate recall, without using test answers to reestimate parameters."""
from word_balanced import prior_codes,balanced
from chain_extension import *
from word_pair import coef_record
def prepare():
 ids=prior_codes()
 s=quick('ext1')
 d=balanced();keep=(ids[d['person']]>=0)
 d={k:x[keep] for k,x in d.items()}
 a=np.load(C/'short_TS.npz')
 raw=ids[d['person']];ps,people=np.unique(raw,return_inverse=True)
 d['person']=people
 X=d['X'];G=len(ps)
 assert set(np.bincount(d['person']).tolist()) and G==126
 v=np.zeros_like(X,dtype=float)
 for k,j in enumerate(ps):
    pr=(s['person']==a['which'][j])&(s['session']<3)
    x=s['X'][pr];r=s['rank'][pr]
    cur=X[people==k]
    total=np.bincount(x.ravel(),minlength=1638)[cur]
    hits=np.bincount(x.ravel(),(r>0).ravel(),minlength=1638)[cur]
    e=logit((hits+2)/(total+4))
    v[people==k]=e-e.mean(1,keepdims=True)
 d['strength']=v
 par=a['coef'][ps]
 return d,par
def simulate(d,par,reps=256):
 lib=maker();_,A,G,_=norms(True)
 N,L=d['X'].shape
 inc=np.zeros((N,L,L),dtype=np.uint16);seq=np.zeros_like(inc)
 for k,p in enumerate(par):
    ix=np.flatnonzero(d['person']==k)
    part={j:v[ix]for j,v in d.items()}
    w,t=kernels(part,p,A,G)
    rank=part['rank'];n=len(rank);psi=np.full(n,p[64],dtype=float)
    first=np.repeat(np.where(rank>0,rank,9999).argmin(1)[:,None],reps,axis=1).astype('int8')
    count=np.repeat((rank>0).sum(1)[:,None],reps,axis=1).astype('int8')
    paths=np.zeros((1,n,L),dtype=np.int8);i0=np.zeros((n,L,L),dtype=np.uint16);s0=np.zeros_like(i0)
    lib.chain(n,L,reps,0,612606+677*k,ptr(w),ptr(t),ptr(psi),ptr(first),ptr(count),ptr(i0),ptr(s0),ptr(paths))
    assert (i0.sum((1,2))==(count.astype(int)**2).sum(1)).all()
    inc[ix]=i0;seq[ix]=s0
 return inc,seq,reps
def check(d,inc,seq,reps):
 x=d['X'];w=d['person'];p=d['pre'];e=d['end']
 n=len(set(w));m=x.shape[1];i,j=np.triu_indices(m,k=1);A=norms(True)[1]
 sim=A[x[:,i],x[:,j]]
 ok=(p==0)[:,None]&((sim>.7)|(sim<.14))&((j-i==1)|(j-i>=6))
 r,k=np.nonzero(ok);i,j=i[k],j[k]
 adj=j-i==1;h=sim[r,k]>.70
 pair=np.minimum(x[r,i],x[r,j])*len(A)+np.maximum(x[r,i],x[r,j])
 a=(np.bincount(pair[adj],minlength=len(A)**2)>0)&(np.bincount(pair[~adj],minlength=len(A)**2)>0)
 g=2*h.astype(int)+adj
 rank=d['rank'];clean=np.argsort(np.argsort(np.where(rank>0,rank,32000),axis=1),axis=1)+1
 hit=(rank>0).astype(float)
 obs=hit[r,i]*hit[r,j];o1=obs*(abs(clean[r,i]-clean[r,j])==1)
 pred=inc[r,i,j]/reps;p1=(seq[r,i,j]+seq[r,j,i])/reps
 cases={'both':(obs,pred),'joined':(o1,p1),'apart':(obs-o1,pred-p1),
        'any':(hit[r,i]+hit[r,j]-obs,(inc[r,i,i]+inc[r,j,j])/reps-pred)}
 rows=[];support=[]
 for ref,base in [('all',np.ones(len(r),bool)),('pooled',a[pair])]:
    for key,(o,y) in cases.items():
        est=[];ps=[]
        for sec in (0,8,16):
            val=np.zeros(2);s=np.zeros(n)
            for z,co in enumerate([1,-1,-1,1]):
                sel=base&(e[r]==sec)&(g==z)
                if key=='both':support.append(dict(basis=ref,end=sec,cell=z,n=sel.sum(),lists=np.unique(r[sel]).size,persons=np.unique(w[r[sel]]).size))
                val+=co*np.array([o[sel].mean(),y[sel].mean()])
                q=o[sel]-y[sel];s+=co*np.bincount(w[r[sel]],weights=q-q.mean(),minlength=n)/len(q)
            est.append(val);ps.append(s)
        for tag,co in [('zero',[1,0,0]),('eight',[0,1,0]),('sixteen',[0,0,1]),('delay_avg',[0,.5,.5]),('zero_less_delayed',[1,-.5,-.5])]:
            vv=np.array(co)@np.array(est);psi=np.array(co)@np.array(ps)
            rows.append(dict(basis=ref,measure=key,delay=tag,n=n,human=vv[0],model=vv[1],**coef_record(vv[0]-vv[1],np.sqrt(psi@psi*n/(n-1)),n)))
 tbl=pd.DataFrame(rows)
 tbl.to_csv(R/'transfer16.csv',index=False);pd.DataFrame(support).to_csv(R/'transfer16_n.csv',index=False)
 print(len(x),n,len(x)//10,'sessions',np.bincount(e[p==0])[::8])
 print(tbl[tbl.measure.eq('both')].round(5).to_string(index=False))
if __name__=='__main__':
 d,par=prepare()
 check(d,*simulate(d,par))
