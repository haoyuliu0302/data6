"""Source terminal rule forecast in other slots and other procedures."""
from move_design import groups,split,load_task,load,R
from reallocation import training
from scipy.special import expit,logit
import numpy as np,pandas as pd,sys,time
NAMES=['unchanged','pair_weight','within','earlier','later','redirect','fixed_BC','both']
def collect(d,A,offset):
    x=d['X'];r=d['rank'];n=x.shape[1]
    picked=groups(x,A,offset)
    y=r[:,n-3-offset:n-offset]
    which=np.select([y[:,k]==1 for k in range(3)],[0,1,2],default=3)
    s,p=np.unique(d['person'],return_inverse=True)
    hist=np.zeros((len(s),3,4))
    for i,k in enumerate(['W','AB','BC']):
        q=picked[k];np.add.at(hist[:,i],(p[q],which[q]),1.)
        assert hist[:,i].sum()==q.sum()
    return s,hist
def learn(counts):
    # Source data columns W, AB and BC. Fit using only W and BC.
    a=counts/counts.sum(-1,keepdims=True)
    e=a[:,:,1];l=a[:,:,2]
    q=e/(e+l)
    def diff(z):return z[:,2]-z[:,0]
    f=diff(q)/(1-q[:,0])
    assert np.isfinite(f).all()and (f<1).all()
    return np.column_stack([diff(logit(e+l)),diff(logit(q)),diff(logit(e)),diff(logit(l)),np.maximum(f,0)])
def apply_rule(kind,d,params,k,offset):
    # k=0 is AB, 1 is BC. Earlier windows have no focal link at the last two positions.
    if kind=='unchanged':return d
    if kind=='fixed_BC':
        if offset:return d
        k=1;kind='within'
    e=d[:,:,k];l=d[:,:,k+1];s=e+l;inside=e/s
    if kind in ['within','both','pair_weight','redirect']:
        qq=inside
        if kind in ['within','both']:qq=expit(logit(inside)+params[:,1,None])
        if kind=='redirect':qq=inside+(1.-inside)*params[:,4,None]
        tot=expit(logit(s)+params[:,0,None]) if kind in ['both','pair_weight'] else s
        pred=d*((1.-tot)/(1.-s))[:,:,None] if kind in ['both','pair_weight']else d.copy()
        pred[:,:,k]=tot*qq;pred[:,:,k+1]=tot*(1.-qq)
        return pred
    if kind not in ('earlier','later'):raise KeyError(kind)
    r=int(kind=='later')
    u=d.copy();u[:,:,k+r]*=np.exp(params[:,2+r,None])
    return u/u.sum(-1,keepdims=True)
def score(w,h,theta,k,offset,smooth=0.):
    view=h[:,k+1];use=view.sum(1)>0
    obs=w[:,use,None]*view[use]
    n=obs.sum((1,2));assert (n>0).all()
    ref=(w@h[:,0])[:,None,:]-w[:,use,None]*h[None,use,0,:]
    ref+=smooth
    assert np.all(ref>0)
    d=ref/ref.sum(-1,keepdims=True)
    results=[]
    cap_checks=[]
    for index in [1,2]:
        rho=np.exp(theta[:,index,None])
        assert (rho>=1).all()
        alpha=d[:,:,k];beta=d[:,:,k+1]
        lower=beta*(alpha+beta)/(rho*alpha+beta)
        upper=rho*alpha/(1+(rho-1)*alpha)
        cap_checks.extend([(lower*obs.sum(-1)).sum(1)/n,(upper*obs.sum(-1)).sum(1)/n])
    for method in NAMES:
        model=apply_rule(method,d,theta,k,offset)
        assert (model>0).all()and np.max(abs(model.sum(-1)-1))<1.e-10
        loss=-(np.log2(model)*obs).sum((1,2))/n
        pairprob=model[:,:,k:k+2].sum(-1)
        count=obs[:,:,k:k+2].sum(-1)
        other=obs.sum(-1)-count
        inside=-(np.log2(model[:,:,k:k+2]/pairprob[:,:,None])*obs[:,:,k:k+2]).sum((1,2))/n
        pairloss=-(np.log2(pairprob)*count+np.log2(1-pairprob)*other).sum(1)/n
        pred=(model*obs.sum(-1,keepdims=True)).sum(1)/n[:,None]
        values=obs.sum(1)/n[:,None]
        assert (loss>=inside+pairloss-1e-9).all()
        if method=='within':assert np.allclose(pred[:,k+1],cap_checks[0])
        if method=='earlier':assert np.allclose(pred[:,k],cap_checks[3])
        results.append(np.column_stack([loss,inside,pairloss,pred,values,*cap_checks]))
    return np.stack(results,axis=1)
def describe(task,unit,offset,k,m,n):
    rows=[]
    for i,method in enumerate(NAMES):
        same=m[:,i,0]-m[:,2,0]
        low,high=np.quantile(same[1:],[.025,.975])
        bonl,bonh=np.quantile(same[1:],[.05/14,1-.05/14])
        f=m[0,i]
        rows.append(dict(task=task,unit=unit,offset=offset,link=['AB','BC'][k],method=method,n=int(n),draws=len(m)-1,
            loss=f[0],within_loss=f[1],pair_loss=f[2],predA=f[3],predB=f[4],predC=f[5],predO=f[6],
            obsA=f[7],obsB=f[8],obsC=f[9],obsO=f[10],within_gain=same[0],lo=low,hi=high,lo7=bonl,hi7=bonh))
    return rows
def mixture(task,unit,offset,k,m,n):
    out=[];a=m[:,0]
    for z,label in enumerate(['within','earlier']):
        for criterion,idx,target in [('later_min',11+z*2,8+k),('early_max',12+z*2,7+k)]:
            u=a[:,target]-a[:,idx]
            lo,hi=np.quantile(u[1:],[.025,.975]);lo8,hi8=np.quantile(u[1:],[.05/16,1-.05/16])
            out.append(dict(task=task,unit=unit,offset=offset,link=['AB','BC'][k],cap=label,criterion=criterion,
                n=int(n),draws=len(m)-1,obs=a[0,target],bound=a[0,idx],estimate=u[0],lo=lo,hi=hi,lo8=lo8,hi8=hi8))
    return out
def run(nboot):
    rng=np.random.default_rng(625023)
    def weights(n):return np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1./n),size=nboot)))
    A=load('ext_metrics')['assoc']
    lab,h=collect(training(),A,0)
    assert len(lab)==177
    counts=(weights(len(lab))@h.reshape(len(lab),12)).reshape(-1,3,4)
    theta=learn(counts)
    pd.DataFrame([dict(coefficient=z,est=t[0],lo=np.percentile(t[1:],2.5),hi=np.percentile(t[1:],97.5),
        **{v+'_'+r:int(counts[0,i,j])for i,v in [(0,'W'),(2,'BC')] for j,r in enumerate('ABCO')})
        for z,t in zip(['pair_weight','within','earlier','later','redirect'],theta.T)]).to_csv(R/'move_parameters.csv',index=False)
    print('source counts',counts[0],[round(x,4)for x in theta[0]],flush=True)
    rows=[];bounds=[];smoothing=[];start=time.monotonic()
    for task in ['paz1','paz2','random']:
        samples={name:load_task(name) for name in split(task)}
        weights_by_modality={}
        for offset,k in [(0,0),(0,1),(1,0),(2,0)]:
            total=0;z=[]
            for name,d in samples.items():
                people,h=collect(d,A,offset)
                key=name[4]if task=='paz2'else '*'
                if key not in weights_by_modality:weights_by_modality[key]=(people,weights(len(people)))
                ids,w=weights_by_modality[key];assert np.array_equal(people,ids)
                mask=h[:,k+1].sum(1)>0
                smooth=0.
                for j in range(0,len(w),250):
                    batch=w[j:j+250]
                    den=(batch@h[:,0])[:,None,:]-batch[:,mask,None]*h[None,mask,0,:]
                    if den.min()<=0:smooth=.5;break
                smoothing.append(dict(task=task,unit=name,link=['AB','BC'][k],offset=offset,added_count=smooth))
                m=np.concatenate([score(w[j:j+100],h,theta[j:j+100],k,offset,smooth)for j in range(0,len(w),100)],axis=0)
                n=h[:,k+1].sum()
                total+=n;z.append(m)
                if len(samples)>1:rows.extend(describe(task,name,offset,k,m,n))
            allcells=describe(task,'mean',offset,k,np.mean(z,axis=0),total)
            rows.extend(allcells)
            bounds.extend(mixture(task,'mean',offset,k,np.mean(z,axis=0),total))
            print(task,offset,k,int(total),[round(float(r['within_gain']),4)for r in allcells],round(time.monotonic()-start,2),flush=True)
    pd.DataFrame(rows).to_csv(R/'move_transfer.csv',index=False)
    pd.DataFrame(smoothing).to_csv(R/'move_smoothing.csv',index=False)
    pd.DataFrame(bounds).to_csv(R/'move_bounds.csv',index=False)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 4000)
