"""A later-session test with per-person weights, smooth similarity effects, interruptions and lapses."""
from word_data import *
from word_quota import logit
from scipy.optimize import minimize
from scipy.stats import t as student
import ctypes as ct,subprocess,platform,math,time
def load():
 src=P/'scripts'/'personal.cpp'
 win=platform.system()=='Windows'
 dst=C/('personal.dll'if win else 'libpersonal.so')
 if not dst.exists() or src.stat().st_mtime>dst.stat().st_mtime:
    subprocess.run(['g++','-std=c++17','-O3','-shared']+(['-static-libgcc','-static-libstdc++']if win else ['-fPIC'])+[str(src),'-o',str(dst)],check=True)
 return ct.CDLL(str(dst.resolve()))
lib=load()
lib.choice.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*7+[ct.c_int]
lib.choice.restype=ct.c_double
def ptr(x):
 assert x.flags.c_contiguous
 return ct.c_void_p(x.ctypes.data)
def spline(x,ticks):
 t=np.array(ticks)
 c=np.minimum(np.maximum(x,t[0]),t[-1])
 l=(np.searchsorted(t,c)-1).clip(min=0,max=len(t)-2)
 return l,(c-t[l])/(t[l+1]-t[l])
def features(d,who,A,G,train=True,split=11):
 mask0=(d['person']==who)&(d['session']<split)
 z=d['X'][mask0];correct=d['rank'][mask0]>0
 freq=np.bincount(z.flatten(),minlength=len(A));tot=np.bincount(z.flatten(),correct.flatten(),minlength=len(A))
 mask=mask0 if train else ((d['person']==who)&(d['session']>=split))
 x=d['X'][mask];r=d['rank'][mask];n,L=x.shape
 assert L<=24 and len(np.unique(d['session'][mask0]))>=1
 cnt,cnt0=tot[x],freq[x]
 if train:
    # each of the 576 words appears once a session
    cnt=cnt-(r>0);cnt0=cnt0-1
 strength=logit((cnt+2.)/(cnt0+4.))
 strength-=strength.mean(axis=1,keepdims=True)
 aa=A[x[:,:,None],x[:,None,:]];aa[:,np.arange(L),np.arange(L)]=0
 S=aa.max(2)
 # positions of last two successful outputs, followed by next output
 order=np.where(r>0,r,30000).argsort(axis=1)
 sr=np.take_along_axis(r,order,axis=1)
 a,k=np.where((np.diff(sr,axis=1)==1)&(sr[:,:-1]>0)&(np.arange(L-1)[None,:]<L-2))
 earlier=(k>0)&(sr[a,k]==sr[a,k-1]+1)
 prev=order[a,k];nxt=order[a,k+1];prev2=order[a,np.maximum(k-1,0)]
 free=(r[a]==0)|(r[a]>r[a,prev,None])
 h,j=np.where(free);length=np.bincount(h);starts=np.r_[0,np.cumsum(length)].astype('int32')
 picks=(free.cumsum(1)[np.arange(len(nxt)),nxt]-1).astype('int32')
 assert np.array_equal(j[starts[:-1]+picks],nxt)and length.min()>=2
 left=prev[h];prev2=prev2[h];live=earlier[h]
 i=a[h];disp=j-left;lag=np.abs(disp)
 A0=aa[i,left,j];G0=G[x[i,left],x[i,j]]
 A2=aa[i,prev2,j];G2=G[x[i,prev2],x[i,j]]
 hA,bA=spline(A0,[-.10,0,.05,.14,.30,.50,.70,.85,.95,1.0])
 hG,bG=spline(G0,[-.3,0,.15,.3,.45,.6,.75,1.])
 codes=np.column_stack([np.searchsorted([1,2,3,5,8,13,24],lag)+(disp<0)*7,14+j,38+hA,48+hG]).astype('int16')
 height=1/np.maximum(abs(j-prev2),1)
 v=np.column_stack([strength[i,j],height*(j>prev2)*live,height*(j<prev2)*live,A2*live,G2*live,S[i,j],
          bA,bG,(lag==1)&(A0>.70)]).astype('float32')
 assert v.shape[1]==9 and codes.max()<=54+0 and codes.min()>=0
 return starts,picks,codes,v
def run(x,pars,kind,score=False):
 starts,pick,idx,mat=x;n=len(pick);g=np.zeros(65)
 out=np.zeros((n,6))if score else None
 val=lib.choice(n,dict(mult=0,plus=1,extra=2,nolapse=0,nolapse_x=2)[kind],ptr(starts),ptr(pick),ptr(idx),ptr(mat),ptr(pars),ptr(g),ptr(out)if score else None,int(kind.startswith('nolapse')))
 assert np.isfinite(val)
 return val,g,out
def fitting(x,kind,warm=None,verify=False):
 penalty=np.ones(65)*.75;penalty[64]=0
 # Sum-model derivative at equal supports is half the log-product derivative.
 # Match effective shrinkage at that point; use the same nuisance covariates.
 if kind=='plus':penalty[:14]/=4.;penalty[38:56]/=4.
 def fg(v):
    ll,g,_=run(x,v,kind)
    return ll+.5*penalty@(v*v),g+penalty*v
 z=np.zeros(65)if warm is None else warm.copy()
 if warm is None:z[64]=.05
 if kind=='plus':z[:14]*=2;z[38:56]*=2
 if kind.startswith('nolapse'):z[64]=0.
 if verify:
    rng=np.random.default_rng(61226)
    v=rng.normal(size=65,scale=.20);v[64]=.09
    direction=rng.normal(size=65);eps=2e-5
    numeric=(fg(v+eps*direction)[0]-fg(v-eps*direction)[0])/(2*eps)
    np.testing.assert_allclose(numeric,fg(v)[1]@direction,rtol=5.e-6,atol=4e-5)
 scale=np.ones(65);scale[64]=.10
 def fn(w):
    a,b=fg(w*scale);return a,b*scale
 result=minimize(fn,z/scale,method='L-BFGS-B',jac=True,bounds=[(-20,20)]*64+[(0,9.95)],options={'ftol':1.e-10,'gtol':1.e-4,'maxiter':480,'maxcor':12})
 if not result.success:raise RuntimeError(result.message)
 return result.x*scale
def run_case(phase,flags=('mult','extra','plus','nolapse','nolapse_x'),split=11,minimum=6):
 data=quick(phase);ids,A,G,D0=norms()
 records=[];params=[]
 for p in np.unique(data['person']):
    s=np.unique(data['session'][data['person']==p])
    if sum(s<split)<minimum or not sum(s>=split):continue
    u=features(data,p,A,G,True,split);v=features(data,p,A,G,False,split)
    fits={}
    for model in flags:
        g=fitting(u,model,fits.get('mult'),not params)
        fits[model]=g
        ll,_,out=run(v,g,model,score=True)
        loss,guess,actual,hit,left,dr=out.T
        np.testing.assert_allclose(ll,loss.sum()*np.log(2))
        for key,m in [('all',left>1),('overlap',hit>0),('early',(hit>0)&(left>=15)),('forward',(hit==1)&(dr>0)),('backward',(hit==1)&(dr<0))]:
            records.append(dict(person=int(p),phase=phase,scale=key,model=model,n=int(m.sum()),bits=loss[m].sum(),actual=actual[m].sum(),pred=guess[m].sum(),brier=((actual-guess)**2)[m].sum()))
        params.append(dict(person=int(p),model=model,phase=phase,n_train=len(u[1]),n_test=len(v[1]),weight=g[62],lapse=g[64],**{'b'+str(j):val for j,val in enumerate(g)}))
    if p%10==0:print(phase,p,time.monotonic(),flush=True)
 return pd.DataFrame(records),pd.DataFrame(params)
def difference(u,count):
    keep=count>0;u=u[keep];count=count[keep];n=len(count)
    total=count.sum();mu=u.sum()/total;score=(u-mu*count)/total
    se=math.sqrt(score@score*n/(n-1));half=student.ppf(.975,n-1)*se
    return dict(est=mu,lo=mu-half,hi=mu+half,se=se,p=2*student.sf(abs(mu/se),n-1)if se>0 else np.nan,positive=int((u>0).sum()),persons=n,trials=int(total))
def summarize(d,prefix='personal'):
 out=[]
 for scale,g in d.groupby('scale'):
    ix=['phase','person']
    arr={m:h.sort_values(ix).reset_index(drop=True)for m,h in g.groupby('model')}
    for m,n in [('extra','mult'),('plus','mult'),('extra','plus'),('nolapse_x','nolapse'),('mult','nolapse')]:
        if m not in arr or n not in arr:continue
        a=arr[m];b=arr[n]
        assert np.array_equal(a.n,b.n)
        v=difference((b.bits-a.bits).to_numpy(),b.n.to_numpy())
        v.update(guess1=a.pred.sum()/a.n.sum(),guess0=b.pred.sum()/b.n.sum(),obs=a.actual.sum()/b.n.sum(),loss1=a.bits.sum()/a.n.sum(),loss0=b.bits.sum()/b.n.sum())
        out.append(dict(scale=scale,model=m,base=n,**v))
 f=pd.DataFrame(out);f.to_csv(R/(prefix+'_gains.csv'),index=False)
 print(f[f.scale.isin(['all','overlap'])][['scale','model','base','est','lo','hi','positive','persons','trials','guess1','guess0','obs']].round(5).to_string(index=False),flush=True)
def main():
 t0=time.monotonic();da=[];pa=[]
 for k in ['development','validation']:
    q,v=run_case(k);da.append(q);pa.append(v)
    q.to_csv(C/('personal_'+k+'.csv'),index=False);v.to_csv(C/('personal_'+k+'_par.csv'),index=False)
 d=pd.concat(da,ignore_index=True);p=pd.concat(pa,ignore_index=True)
 summarize(d)
 groups=p.groupby('model').agg(N=('weight','size'),hits=('weight',lambda x:sum(x<0)),median=('weight','median'),mean=('weight','mean'),eps=('lapse','median'),top=('lapse','max'),floor=('lapse',lambda t:sum(t<1e-8)))
 groups.to_csv(R/'personal_fitted.csv');print(groups.round(4).to_string(),'Seconds',time.monotonic()-t0)
if __name__=='__main__':main()
