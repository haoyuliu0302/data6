"""Train reference rules on PEERS Experiment 1 only; no dependency on new outcomes."""
from entry_choice import expanded,estimate_entry,probabilities,test_gradient,models,directed,norms,quick,entry_run
from penn_design import C,P,R
import json,numpy as np,pandas as pd
from scipy.special import logit
def make_design(X,rank,item_log,A,G,F):
    # Reuse the tested 72-feature design. Replace *all* personal memory terms
    # with the fixed source word predictor before scoring or optimizing.
    n,L=X.shape
    assert L<=24 and L>=3 and X.shape==rank.shape
    # Create an empty-memory training row, which cannot supply response data.
    d=dict(X=np.concatenate([X[:1],X]),rank=np.concatenate([np.zeros_like(rank[:1]),rank]),
           person=np.zeros(n+1,int),session=np.r_[0,np.ones(n,int)])
    z=expanded(d,0,A,G,F,False,1)
    starts,y,c,v,old=z
    order=np.where(rank>0,rank,30000).argsort(1)
    sr=np.take_along_axis(rank,order,axis=1)
    row,pos=np.where((np.diff(sr,axis=1)==1)&(sr[:,:-1]>0)&(np.arange(L-1)[None,:]<L-2))
    h=np.repeat(np.arange(len(row)),np.diff(starts))
    j=c[:,1]-14
    b=item_log[X];b=b-b.mean(1,keepdims=True)
    v[:,0]=b[row[h],j]
    assert np.array_equal(j[starts[:-1]+y],order[row,pos+1])
    assert len(starts)==len(row)+1 and np.min(np.diff(starts))>=2
    return z,(row,pos,order)
def train():
    d=quick('ext1');ids,A,G,_=norms(True);F=directed(True)
    people=np.load(C/'short_TS.npz')['which']
    assert len(people)==177
    sel=np.isin(d['person'],people)&(d['session']<3)
    X=d['X'][sel];rank=d['rank'][sel];person=d['person'][sel];L=X.shape[1]
    def stats(f):
        x=X[f].ravel();n=len(A)
        return np.bincount(x,minlength=n),np.bincount(x,weights=(rank[f]>0).ravel(),minlength=n)
    den,num=stats(np.ones(len(X),bool))
    full=logit((num+2)/(den+4));tr=[]
    for pid in people:
        u=person==pid;da,db=stats(u)
        log=logit((num-db+2)/(den-da+4))
        assert u.sum()==48
        tr.append(make_design(X[u],rank[u],log,A,G,F)[0])
    test_gradient(tr[0])
    assert len(tr)==177 and sum(len(k[1])for k in tr)==62036
    params={'words':full};rows=[]
    for m,lab in enumerate(models):
        pp,rec=estimate_entry(tr,m)
        assert np.array_equal(pp,np.broadcast_to(pp[0],pp.shape))
        params[lab]=pp[0]
        rows.append(dict(model=lab,people=len(tr),lists=len(X),n_cues=np.sum(den>0),**rec))
        print(lab,rows[-1],flush=True)
    np.savez(C/'frozen_group.npz',**params)
    pd.DataFrame(rows).to_csv(R/'frozen_group.csv',index=False)
if __name__=='__main__':train()
