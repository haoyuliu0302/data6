"""Occurrence-level construction using original study order, never following the partner in order to determine which came first."""
from b1_entry import load,C,R,point,cluster,gap,residual
import numpy as np,pandas as pd
def data(tag):
    # Same numerical word labels across tasks, no individual data in exports.
    v=load('ext_metrics')
    if tag=='delayed':
        mm=load('word_metrics')
        ix=dict(zip(v['words'],range(len(v['words']))))
        convert=np.array([ix.get(x,-1)for x in mm['words']],dtype='int32')
        out=[];start=0
        for lab in ['development','validation']:
            d=load('trials_'+lab);n=len(d['X'])
            who=np.unique(d['person'],return_inverse=True)[1]
            out.append(dict(X=convert[d['X']],rank=d['rank'],person=who+start,session=d['session'],L=d['L'],
                phase=np.full(n,lab=='validation'),task=np.zeros(n,int)))
            start+=who.max()+1
        d={k:np.concatenate([r[k]for r in out])for k in out[0]}
        assert d['X'].min()>=0 and np.unique(d['person']).size==127
        assert np.allclose(v['assoc'][convert[:,None],convert[None,:]][(convert[:,None]>=0)&(convert[None,:]>=0)],mm['assoc'][(convert[:,None]>=0)&(convert[None,:]>=0)],atol=1e-7)
        return d
    if tag=='immediate':
        d=load('trials_ext1');a=d['task']
        d['task']=np.where(a.min(1)==a.max(1),a[:,0]+1,3).astype('int32')
        return d
    if tag=='random':
        d=load('random_lists')
        keep=d['included']
        return dict(X=d['X'][keep],rank=d['rank'][keep],person=d['person'][keep],
            session=np.zeros(keep.sum(),int),L=d['visit'][keep]+1,task=d['condition'][keep])
    if tag=='switch':
        d=load('instruction')
        return dict(X=d['X'].reshape(-1,16),rank=d['rank'].reshape(-1,16),person=np.repeat(np.arange(len(d['X'])),2),
            session=np.zeros(d['X'].shape[0]*2,int),L=np.tile([1,2],len(d['X'])),task=np.repeat(2*d['test']+d['study'],2))
    # paz1v12, paz2a24, etc.
    if tag.startswith('paz'):
        d=load('paz_scored');e=int(tag[3]);ch=tag[4];ll=int(tag[5:])
        mask=(d['exp']==e)&(d['length']==ll)&(d['audio']==(ch=='a'))
        return dict(X=d['X'][mask,:ll],rank=d['rank'][mask,:ll],person=d['person'][mask],session=np.zeros(mask.sum(),int),
                    L=d['list'][mask],task=d['pace'][mask])
    raise ValueError(tag)
def indices(d,adjacent=True,skip_seam=False):
    x=d['X'];n,L=x.shape;A=load('ext_metrics')['assoc']
    if adjacent:
        i=np.arange(L-1);j=i+1
        if skip_seam and L==24:i=i[i!=11];j=i+1
    else:i,j=np.triu_indices(L,k=6)
    val=A[x[:,i],x[:,j]]
    rows,k=np.nonzero((val>.70)|(val<.14))
    h=val[rows,k]>.70
    return rows.astype('int32'),i[k].astype('int32'),j[k].astype('int32'),h
def construct(d,tag,adjacent=True,remote_only=False):
    X=d['X'];n,L=X.shape
    r,i,j,h=indices(d,adjacent,tag.startswith('paz'))
    a=X[r,i].astype('int32');b=X[r,j].astype('int32')
    sign=np.where(a<b,1,-1).astype('int8')
    pair=np.minimum(a,b)*1638+np.maximum(a,b)
    raw=d['rank'];s=np.where(raw>0,raw,10000)
    order=np.argsort(s,axis=1)
    slots=np.argsort(order,axis=1)
    ra=s[r,i];rb=s[r,j];first=np.minimum(ra,rb)
    hit=first<10000;both=(ra<10000)&(rb<10000)
    z=(ra<rb).astype('int8')-(rb<ra).astype('int8')
    seq=both&(np.abs(slots[r,i]-slots[r,j])==1)
    assert (abs(z)==hit).all()and(seq<=both).all()
    t=np.minimum(slots[r,i],slots[r,j])
    prev=order[r,np.maximum(t-1,0)]
    uninterrupted=hit&(t>0)&(s[r,prev]==first-1)
    remote=uninterrupted&(np.minimum(abs(prev-i),abs(prev-j))>=6)
    if not adjacent:remote&=(prev<i)|(prev>j)
    q=np.flatnonzero(remote if remote_only else np.ones(len(h),bool))
    # terminal or neither entries cannot produce another success
    k=(raw>0).sum(1)
    block=dict(r=r,j=i,other=j,pid=d['person'][r].astype('int32'),h=h,pair=pair,a=a,b=b,sign=sign,z=z,hit=hit,both=both,
         seq=seq,unbroken_pair=both&(abs(ra-rb)==1),qslot=(t+1).astype('int8'),earlier=(z>0),prev=prev.astype('int8'),
         side=(prev>j),valid=uninterrupted,remote=remote,K=k[r].astype('int8'),session=d['session'][r].astype('int16'),
         listnum=d['L'][r].astype('int16'),task=d['task'][r].astype('int16'))
    e=pd.DataFrame({name:v[q]for name,v in block.items()})
    assert np.all((e.z==0)==~e.hit)
    return e
def basic_info(label,c,v,psi,pid,word):
    u=point(v,cluster(psi,pid));w=point(v,cluster(psi,word))
    return dict(metric=label,contrast=c,**u,lex_lo=w['lo'],lex_hi=w['hi'])
def order_weights(e,person=True,kind='primary'):
    # Balance order within a pre-outcome design cell, then weight words and people.
    pairs=e.pair.to_numpy(dtype='int64')
    key=e.pid.to_numpy(dtype='int64')*3000000+pairs if person else pairs
    code=np.unique(key,return_inverse=True)[1]
    flag=e.sign.to_numpy()>0;f=np.bincount(code,weights=flag);b=np.bincount(code)-f
    inboth=(f>0)&(b>0)
    ok=inboth[code]
    if person:
        people=e.pid.to_numpy()
        keep=np.intersect1d(people[ok&e.h.to_numpy()],people[ok&~e.h.to_numpy()])
        ok&=np.isin(people,keep)
    if kind=='first':
        o=np.flatnonzero(ok)
        c=code[o]*2+flag[o]
        # require d to be chronologically sorted within a participant
        ids=o[np.unique(c,return_index=True)[1]]
        ok[:]=False;ok[ids]=True
    u=e[ok].copy().reset_index(drop=True)
    q=code[ok];F=f[q];B=b[q];dirs=flag[ok]
    if kind=='first':w=np.ones(len(q))
    else:
        harm=F*B/(F+B)if kind=='harmonic'else 1.
        w=harm/np.where(dirs,F,B)
    check=pd.DataFrame(dict(code=q,m=w*u.sign))
    assert np.max(np.abs(check.groupby('code').m.sum()))<1.e-8
    h=u.h.to_numpy().astype(int)
    if person:
        member=u.pid.to_numpy()*2+h;w=w/np.bincount(member,weights=w)[member]
    w=w/np.bincount(h,weights=w)[h]
    for val in [0,1]:
        s=h==val
        assert abs(w[s].sum()-1)<1e-9
        assert abs(w[s&dirs].sum()-.5)<1e-9
    u['weight']=w;u['unit']=q;u['count_early']=F;u['count_late']=B
    return u
def crossover(e,tag,within,method):
    u=order_weights(e,within,method);pid=u.pid.to_numpy();lex=u.pair.to_numpy();h=u.h.to_numpy();w=u.weight.to_numpy()
    z=u.z.to_numpy();reach=u.hit.to_numpy();one=reach&~u.both.to_numpy();seq=u.seq.to_numpy();sep=u.both.to_numpy()&~seq
    assert np.array_equal(z,z*(one.astype(int)+sep+seq))
    measures={'net':z,'reach':reach,'early_if_reached':(z>0),'early':(z>0),'later':(z<0),
       'only_one_net':z*one,'consecutive_net':z*seq,'separated_net':z*sep,'consecutive':seq,
       'both':u.both.to_numpy(),'strong_first_slot':reach&(u.qslot.to_numpy()==1)}
    out=[];stats=[]
    for m in [h,~h]:
        stats.append(dict(task=tag,method=method,strong=int(h[m][0]),appearances=int(m.sum()),
            design_cells=int(u.unit[m].nunique()),persons=int(u.pid[m].nunique()),word_pairs=int(u.pair[m].nunique()),
            mean_reached=float(np.mean(reach[m])),max_weight=w[m].max(),n_effective=1./(w[m]@w[m])))
    for field,y in measures.items():
        den=reach.astype(float)if field=='early_if_reached'else np.ones(len(h))
        est=[];infl=[]
        for k in [h,~h]:
            d=w[k]@den[k];s=(w[k]@y[k])/d
            score=np.where(k,w*(y-s*den)/d,0)
            est.append(s);infl.append(score)
        rec=basic_info(field,'strong_minus_weak',est[0]-est[1],infl[0]-infl[1],pid,lex)
        out.append(dict(task=tag,method=method,strong=est[0],weak=est[1],**rec))
    b=pd.DataFrame(out).set_index('metric')
    for col in ['strong','weak']:
        np.testing.assert_allclose(b.loc['net',col],b.loc['reach',col]*(2*b.loc['early_if_reached',col]-1))
    print(tag,method,len(u),'strong',int(h.sum()),'units',u.unit.nunique(),'people',u.pid.nunique(),flush=True)
    return out,stats
