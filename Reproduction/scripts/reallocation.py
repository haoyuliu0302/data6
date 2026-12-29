"""Exploratory transport of one log-odds shift, with only a weak-pair intercept
estimated in each target stratum. Bootstrap refits both source and weak controls.
Prediction outcomes are E (penultimate), L (last), and other including no valid start.
"""
from end_start import data,load_task,load,definitions,wmask,R,C
import numpy as np,pandas as pd,sys,time
from scipy.special import expit,logit
MODELS=['unchanged','tail','order','earlier','last']
def training():
    d=data('immediate')
    sub=load('short_TS')['which']
    sel=(d['session']<3)&np.isin(d['person'],sub)
    return {k:d[k][sel]for k in ('person','rank','X')}
def grouped(d,metrics,scope,extra=None):
    high,use=wmask(d,metrics,scope)
    if extra is not None:use&=extra
    y=d['rank'];k=np.where(y[:,-2]==1,0,np.where(y[:,-1]==1,1,2))
    s,p=np.unique(d['person'],return_inverse=True)
    hist=np.zeros((len(s),2,3))
    np.add.at(hist,(p[use],high[use].astype(int),k[use]),1)
    return s,hist
def effects(count):
    # Positive: higher odds of specified category (earlier vs last for order).
    loc=count/count.sum(-1,keepdims=True)
    lhs,rhs,other=loc.transpose(2,0,1)
    u=np.stack([np.zeros_like(lhs),logit(1.-other),np.log(lhs/rhs),logit(lhs),logit(rhs)],-1)
    return u[:,1]-u[:,0]
def predict(f,base,b):
    e,l,o=base.transpose(2,0,1)
    total=e+l;inside=e/total
    if f==0:return base
    if f==1 or f==2:
        if f==1:total=expit(logit(total)+b)
        else:inside=expit(logit(inside)+b)
        return np.stack([total*inside,total*(1.-inside),1.-total],axis=-1)
    p=base.copy();p[:,:,0 if f==3 else 1]*=np.exp(b)
    return p/p.sum(-1,keepdims=True)
def score(weights,cell,effects0):
    mask=cell[:,1,:].sum(1)>0
    source=weights@cell[:,0]
    # Remove every appearance of this person's weak records before scoring their strong ones.
    w=weights[:,mask]
    ref=source[:,None,:]-w[:,:,None]*cell[mask,0,:][None,:,:]
    if (ref<=0).any():raise ValueError('a weak control category is empty')
    prior=ref/ref.sum(-1,keepdims=True)
    obs=cell[mask,1,:][None,:,:]*w[:,:,None];den=obs.sum((1,2))
    n_end=obs[:,:,:2].sum(-1)
    arr=[]
    for f in range(len(MODELS)):
        q=predict(f,prior,effects0[:,f:f+1])
        loss=(-np.log2(q)*obs).sum((1,2))/den
        lp=np.log2(q.sum(-1) - q[:,:,2])
        component=-(lp*n_end+np.log2(q[:,:,2])*obs[:,:,2]).sum(1)/den
        assert np.isfinite(loss).all() and (loss>=component-1e-10).all()
        agg=(obs.sum(-1,keepdims=True)*q).sum(1)/den[:,None]
        assert np.max(abs(agg.sum(1)-1))<1e-8
        arr.append(np.column_stack([loss,component,loss-component,agg,obs.sum(1)/den[:,None]]))
    return np.stack(arr,axis=1)
def describe(m,task,scope,sub,n,nboot):
    rows=[]
    for j,name in enumerate(MODELS):
        r=m[:,j,:];ref=m[:,2,:]
        dif=r-ref
        lo,hi=np.quantile(dif[1:,0],[.025,.975])
        sl,sh=np.quantile(dif[1:,0],[.00625,.99375])
        rows.append(dict(task=task,scope=scope,subset=sub,n=int(n),draws=nboot,model=name,loss=r[0,0],loss_pair=r[0,1],loss_inside=r[0,2],
           pred_E=r[0,3],pred_L=r[0,4],pred_O=r[0,5],obs_E=r[0,6],obs_L=r[0,7],obs_O=r[0,8],order_gain=dif[0,0],lo=lo,hi=hi,simultaneous_low=sl,simultaneous_high=sh))
    return rows
def run(nboot=4000):
    rng=np.random.default_rng(621104)
    a,b,_=definitions()
    metrics=(a,b,load('extension_vectors')['W'])
    start=time.monotonic()
    src=training();who=np.unique(src['person']);assert len(who)==177
    def counts(n):return np.vstack([np.ones((1,n)),rng.multinomial(n,np.full(n,1./n),size=nboot)]).astype('float64')
    training_w=counts(len(who));source=[];records=[]
    labels=['paz1','paz2','delayed','random']
    for sc in ['all','clean','weak_previous','word2vec']:
        ids,t=grouped(src,metrics,sc);assert np.array_equal(ids,who)
        lam=effects((training_w@t.reshape(len(t),-1)).reshape(-1,2,3))
        for j,u in enumerate(MODELS):
            source.append(dict(scope=sc,model=u,coef=lam[0,j],low=np.percentile(lam[1:,j],2.5),high=np.percentile(lam[1:,j],97.5),
                 E_w=t[:,0,0].sum(),L_w=t[:,0,1].sum(),O_w=t[:,0,2].sum(),E_s=t[:,1,0].sum(),L_s=t[:,1,1].sum(),O_s=t[:,1,2].sum()))
        print('source',sc,lam[0].round(4),flush=True)
        for label in labels:
            if label in ['delayed','random']and sc not in ['all','clean']:continue
            names=[label+k+str(m)for k in ['v','a']for m in [12,24]]if label.startswith('paz')else [label]
            samples=[grouped(load_task(k),metrics,sc)for k in names]
            # In experiment 2 each participant has just one modality; resample within
            # a modality so that both lengths for any participant stay in one cluster.
            ws={}
            results=[];N=0
            for name,(p,c) in zip(names,samples):
                strata=name[4]if label=='paz2'else 'both'
                if strata not in ws:ws[strata]=(p,counts(len(p)))
                old,w=ws[strata];assert np.array_equal(p,old)
                m=np.concatenate([score(w[i:i+80],c,lam[i:i+80])for i in range(0,nboot+1,80)],axis=0)
                results.append(m);n=int(c[:,1].sum());N+=n
                if len(names)>1:records.extend(describe(m,label,sc,name,n,nboot))
            out=describe(np.mean(results,axis=0),label,sc,'whole',N,nboot)
            records.extend(out)
            print('est',label,N,np.round([x['order_gain']for x in out],4),round(time.monotonic()-start,1),flush=True)
    pd.DataFrame(source).to_csv(R/'reallocation_parameters.csv',index=False)
    pd.DataFrame(records).to_csv(R/'reallocation.csv',index=False)
if __name__=='__main__':run(int(sys.argv[1])if len(sys.argv)>1 else 4000)
