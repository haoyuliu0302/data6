"""Conditional choice of endpoint under observed histories, with all final reports retained.
No scoring condition on whether the partner was ever recalled. Includes all strong
or weak adjacent opportunities meeting the risk-set rule, with support separately.
"""
from entry_replay import *
def probabilities(z,p,mode):
    starts,b,c,v,_=z
    c=c.astype('int32');v=v.astype(float)
    s=p[c[:,0]]+p[c[:,1]]+v[:,:6]@p[56:62]
    for j,d in [(2,6),(3,7)]:s+=p[c[:,j]]*(1-v[:,d])+p[c[:,j]+1]*v[:,d]
    s+=p[62]*v[:,8]+v[:,9:14]@p[65:70]
    if mode:s+=v[:,12+2*mode:14+2*mode]@p[70:72]
    v=np.exp(s);den=np.add.reduceat(v,starts[:-1]);ns=np.diff(starts)
    ans=(1.-p[64])*v/np.repeat(den,ns)+p[64]/np.repeat(ns,ns)
    np.testing.assert_allclose(-np.log2(ans[starts[:-1]+b]),entry_run(z,p,mode,True)[2][:,0],rtol=1e-6)
    return ans
def profile(source):
    sh=source!='bridge';_,A,G,_=norms(sh);F=directed(sh)
    if source=='transfer':
        d,batch,test,idx=transfer_data()
    else:
        base,phase,batch,d,_,_,*_=setup(sh)
        test=[];cut=3 if sh else 11
        for label in (['ext1'] if sh else ['development','validation']):
            raw=quick(label)
            for z in batch:
                if z['origin']==label:test.append(expanded(raw,z['id'],A,G,F,False,cut))
        idx=np.arange(len(batch))
    names=models
    P0={name:np.load(C/(('short'if sh else 'bridge')+'_entry_'+name+'.npz'))['coef'][idx]for name in names}
    old=np.load(C/(('short'if sh else 'bridge')+'_partial.npz'))['coef'][idx]
    P0['plain']=np.pad(old,((0,0),(0,7)))
    X=d['X'];n,L=X.shape
    H,I,J,pair,strong=makepairs(d,A,.70,external=sh)
    support=np.zeros((n,L),bool);at=J-I==1
    support[H[at],I[at]]=True
    out=[];start=0
    for pid,(b,z) in enumerate(zip(batch,test)):
        x=b['X'];rank=b['rank'];K=(rank>0).sum(1)
        order=np.where(rank>0,rank,30000).argsort(axis=1)
        sr=np.take_along_axis(rank,order,axis=1)
        row,pos=np.where((np.diff(sr,axis=1)==1)&(sr[:,:-1]>0)&(np.arange(L-1)[None,:]<L-2))
        previous=order[row,pos];entered=order[row,pos+1]
        a,y,c,v,_=z
        setindex=np.full((len(row),L),-1,dtype='int32')
        setindex[np.repeat(np.arange(len(row)),np.diff(a)),c[:,1]-14]=np.arange(len(c))
        assert np.array_equal(a[:-1]+y,setindex[np.arange(len(row)),entered])
        pr={name:probabilities(z,P0[name][pid],k if k<3 else 0) for k,name in enumerate(names+['plain'])}
        for shift in [-1,1]:
            other=entered+shift
            take=np.flatnonzero((other>=0)&(other<L)&(setindex[np.arange(len(entered)),np.clip(other,0,L-1)]>=0))
            h=row[take];i=np.minimum(entered[take],other[take]);j=i+1;prev=previous[take]
            first=x[h,i];second=x[h,j];sim=A[first,second]
            left=x[h,np.maximum(0,i-1)];right=x[h,np.minimum(L-1,j+1)]
            clean=((i==0)|(A[left,first]<.4))&((j==L-1)|(A[right,second]<.4))
            d0=dict(person=pid,earlier=(entered[take]==i).astype(float),strong=sim>.70,weak=sim<.14,
                far=(np.minimum(abs(prev-i),abs(prev-j))>=6),last=pos[take]+2==K[h],
                common=support[start+h,i],interior=(i>=2)&(j<=L-3),isolated=clean,reverse=F[first,second]<F[second,first],
                first=first,second=second,slot=i,previous=prev,outslot=pos[take]+2)
            for name,probs in pr.items():
                x0=probs[setindex[take,i]];x1=probs[setindex[take,j]]
                d0[name]=x0/(x0+x1)
            out.append(pd.DataFrame(d0))
        start+=len(x)
    a=pd.concat(out,ignore_index=True)
    assert start==len(X)
    code=a['first']*len(A)+a['second'];rev=a['second']*len(A)+a['first']
    a['swap']=rev.isin(code)
    rows=[]
    for title,flag in [('strong',a.strong),('weak',a.weak),('support',a.strong&a.common),
           ('interior',a.strong&a.interior),('remote',a.strong&a.far),('isolated',a.strong&a.isolated),
           ('reversed_direct',a.strong&a.reverse),('both_orders',a.strong&a.swap),
           ('final',a.strong&a['last']),('more_follow',a.strong&~a['last'])]:
        w=a[flag];ng=w.person.nunique()
        for name in ['direction','static','available','plain']:
            obs=w.earlier.to_numpy();p=w[name].to_numpy();pid=w.person.to_numpy()
            ll=-np.log2(np.where(obs>0,p,1-p))
            one=dict(task=source,sample=title,model=name,n=len(w),persons=ng,actual=obs.mean(),predicted=p.mean(),bits=ll.mean())
            one.update(metric(obs-p,pid))
            ref=w.direction.to_numpy() if name!='available' else w.static.to_numpy()
            ab=-np.log2(np.where(obs>0,ref,1-ref))-ll
            loss=metric(ab,pid);one.update({('loss_'+k):v for k,v in loss.items()})
            rows.append(one)
    # Human strong-minus-weak difference, matched to exact position and immediately preceding position.
    # Repeated neighbors sharing a word stay in the same participant cluster.
    adjusted=[]
    for title,mask in [('all',a.strong|a.weak),('remote',(a.strong|a.weak)&a.far),('interior',(a.strong|a.weak)&a.interior)]:
        q=a[mask];g=q.person.to_numpy()
        ids=[g,(L*q.slot+q.previous).to_numpy(),q.outslot.to_numpy()]
        for spec,zz in [('positions',ids),('words',ids+[q['first'].to_numpy(),q['second'].to_numpy()])]:
            fe=sc.describe(zz);hi=q.strong.to_numpy().astype(float)
            v=sc.center(hi,fe);weights=v/(v@hi)
            for name in ['observed','direction','static','available']:
                y=(q.earlier if name=='observed' else q.earlier-q[name]).to_numpy()
                coef=weights@y
                infl=np.bincount(g,weights=weights*(sc.center(y,fe)-v*coef));ng=len(np.unique(g))
                adjusted.append(dict(task=source,sample=title,adjustment=spec,outcome=name,n=len(g),
                    **coef_record(coef,np.sqrt(infl@infl*ng/(ng-1)),ng)))
    pd.DataFrame(adjusted).to_csv(R/('entry_adjusted_'+source+'.csv'),index=False)
    f=pd.DataFrame(rows);f.to_csv(R/('entry_choice_'+source+'.csv'),index=False)
    print(source,f[(f.model=='direction')|((f['sample']=='strong')&f.model.isin(['available','static']))][['sample','model','n','actual','predicted','est','lo','hi']].round(4).to_string(index=False),flush=True)
if __name__=='__main__':
    for task in ('short','bridge','transfer'):profile(task)
