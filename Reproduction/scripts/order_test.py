"""Conditional entry, signed preference controls, and continuation diagnostics."""
from order_design import *
from scipy.special import logit
def residual_many(A,keys,signed=None,eps=1e-9):
    a=np.asarray(A,dtype=float).copy();groups=[]
    if signed is not None:
        idx,f=signed
        _,u,n=np.unique(idx,return_inverse=True,return_counts=True)
        groups.append((u,n,np.asarray(f,dtype=float)))
    for k in keys:
        _,u,n=np.unique(np.asarray(k),return_inverse=True,return_counts=True)
        groups.append((u,n,None))
    for it in range(7500):
        err=0.
        for ix,size,sgn in groups:
            for j in range(a.shape[1]):
                if sgn is not None:
                    d=np.bincount(ix,weights=a[:,j]*sgn)/size
                    a[:,j]-=d[ix]*sgn
                else:
                    d=np.bincount(ix,weights=a[:,j])/size
                    a[:,j]-=d[ix]
                err=max(err,float(np.abs(d).max()))
        if err<eps:return a
    # Very sparse signed groups can converge slowly under alternating projections.
    # A column-normalized least-squares projection computes the identical estimand.
    from scipy.sparse import hstack,coo_matrix
    from scipy.sparse.linalg import lsmr
    nr=len(a);cols=[]
    for ix,size,sgn in groups:
        val=(1. if sgn is None else sgn)/np.sqrt(size[ix])
        cols.append(coo_matrix((val,(np.arange(nr),ix)),shape=(nr,len(size))))
    M=hstack(cols,format='csr')
    for j in range(a.shape[1]):
        res=lsmr(M,A[:,j],atol=2e-13,btol=2e-13,maxiter=10000)
        a[:,j]=A[:,j]-M@res[0]
        assert abs(M.T@a[:,j]).max()<1e-7
    print('sparse projection',len(a),np.linalg.norm(a[:,0]),flush=True)
    return a
def temporal_link(e):
    q=e.copy()
    q['unitkey']=q.pid.astype('int64')*3000000+q.pair
    q=q.sort_values(['pid','session','listnum','j']).reset_index(drop=True)
    first=q.groupby('unitkey',sort=False)
    prev=first.sign.shift(1,fill_value=0)
    q['past_align']=q.sign*prev
    q['encounter']=np.minimum(first.cumcount(),4)
    return q
def estimation(z,tag,contrast='ordinary',slope='plain',controls='position'):
    # Absorb all label-invariant context terms. Signed intercepts change sign when
    # the lexical identities trade positions and therefore capture fixed favorites.
    q=z;flip=None;support={};extra=[]
    if slope!='plain':
        unit=q.pid.to_numpy(dtype='int64')*3000000+q.pair if slope=='personal'else q.pair
        ix=np.unique(unit,return_inverse=True)[1];counts=np.bincount(ix)
        pos=np.bincount(ix,weights=q.sign>0);both=(pos>0)&(pos<counts)
        keep=counts[ix]>=2
        support=dict(cells_both=int(both.sum()),strong_both=int(len(np.unique(ix[both[ix]&q.h.to_numpy()]))),
                     rows_both=int(both[ix].sum()),people_both=q.pid[both[ix]].nunique())
        if support['strong_both']<2:return None
        q=q[keep];flip=(ix[keep],q.sign.to_numpy())
    pid=q.pid.to_numpy();lex=q.pair.to_numpy();y=q.earlier.to_numpy().astype(float);x=q.h.to_numpy().astype(float)
    pos=q.prev.to_numpy().astype('int64')*1024+q.j.to_numpy()*32+q.other.to_numpy()
    keys=[pid,pos,q.qslot,q.task]
    if slope=='plain':keys.extend([q.a,q.b])
    if controls=='past':keys.extend([q.session,q.K,q.past_align,q.encounter])
    if controls=='history':keys.extend([q.session,q.K])
    mat=residual_many(np.column_stack([x,y]),keys,flip)
    v,u=mat.T;v2=v@v
    if v2<.01:
        return dict(task=tag,contrast=contrast,slope=slope,controls=controls,n=len(q),strong=int(x.sum()),effinfo=v2,
              status='not estimable: residual exposure sum of squares below 0.01',est=np.nan,lo=np.nan,hi=np.nan,**support)
    beta=v@u/v2;psi=(v/v2)*(u-v*beta)
    stats=basic_info('earlier_entry',contrast,beta,psi,pid,lex)
    info=dict(task=tag,slope=slope,controls=controls,n=len(q),strong=int(x.sum()),people_high=len(np.unique(pid[x>0])),
        strong_rate=y[x>0].mean(),weak_rate=y[x==0].mean(),effinfo=v2,**support,**stats)
    return info,pd.Series(psi).groupby(pid).sum(),pd.Series(psi).groupby(lex).sum()
def continuation(q,tag,label,strict=False):
    p=q.pid.to_numpy();g=q.h.to_numpy();d=q.earlier.to_numpy();y=(q.unbroken_pair if strict else q.seq).to_numpy().astype(float)
    out=[]
    for scale in ['probability','logodds']:
        ds=[];ps=[];rates=[]
        for grp in [g,~g]:
            v=0.;inf=np.zeros(len(p))
            for sub,sign in [(d,1),(~d,-1)]:
                w=grp&sub
                if w.sum()==0:return out
                m=y[w].mean();rates.append(m)
                if scale=='logodds' and (m==0 or m==1):return out
                v+=sign*(m if scale=='probability'else logit(m))
                inf[w]+=sign*(y[w]-m)/w.sum()*(1 if scale=='probability'else 1/(m*(1-m)))
            ds.append(v);ps.append(inf)
        res=point(ds[0]-ds[1],cluster(ps[0]-ps[1],p))
        out.append(dict(task=tag,subset=label,scale=scale,strict=strict,n=len(p),strong=g.sum(),strong_early=rates[0],strong_late=rates[1],weak_early=rates[2],weak_late=rates[3],strong_gain=ds[0],weak_gain=ds[1],**res))
    return out
def remote_far(d,tag):
    z=[]
    for k in range(0,len(d['X']),1400):
        a={h:v[k:k+1400]for h,v in d.items()if len(v)==len(d['X'])}
        v=construct(a,tag,False,True);z.append(v)
    return pd.concat(z,ignore_index=True)
def combine(obj,tag,label):
    info,p,lex=zip(*obj)
    vv=np.array([m['est']for m in info]).mean()
    def group(sides):
        z=pd.concat(sides,axis=1).fillna(0.)
        return point(vv,z.to_numpy().mean(1))
    s=group(p);u=group(lex)
    return dict(task=tag,subset=label,levels=len(obj),n=sum(i['n']for i in info),strong=sum(i['strong']for i in info),**s,lex_lo=u['lo'],lex_hi=u['hi'])
def dif(x,y,label):
    v=x[0]['est']-y[0]['est']
    def diff(one,two):
        z=one.subtract(two,fill_value=0.)
        return point(v,z.to_numpy())
    s=diff(x[1],y[1]);a=diff(x[2],y[2])
    return dict(task=x[0]['task'],contrast=label,**s,lex_lo=a['lo'],lex_hi=a['hi'])
def analysis(tag):
    d=data(tag);e=construct(d,tag);isPEERS=tag in ('delayed','immediate')
    e=temporal_link(e)if isPEERS else e
    xo=[];support=[];fx=[];follow=[];diff=[];raw={}
    def cross(person,method):
        u,v=crossover(e,tag,person,method)
        for arr in (u,v):
            for k in arr:k['who']='within'if person else 'across'
        xo.extend(u);support.extend(v)
    if tag=='delayed':
        for k in ['primary','first','harmonic']:cross(True,k)
    if isPEERS or tag.startswith('paz'):
        cross(False,'harmonic')
    if tag.startswith('paz'):cross(False,'primary')
    def estimate(a,scope='all',method='plain',control='position'):
        if min(a.h.sum(),(~a.h).sum())<3:
            fx.append(dict(task=tag,contrast=scope,slope=method,controls=control,n=len(a),strong=int(a.h.sum()),status='not estimable: under three presentations at one strength',est=np.nan,lo=np.nan,hi=np.nan));return
        x=estimation(a,tag,scope,method,control)
        if x is None:
            fx.append(dict(task=tag,contrast=scope,slope=method,controls=control,status='not estimable: fewer than two strong cells observed in both orders',est=np.nan,lo=np.nan,hi=np.nan));return
        if isinstance(x,dict):
            fx.append(x);return
        fx.append(x[0]);raw[scope,method,control]=x
    u=e[e.valid].copy()
    estimate(u)
    estimate(u,'all','lexical')
    estimate(u[u.other<d['X'].shape[1]-2],'trim_last2')
    if tag=='delayed':
        estimate(u,'all','personal')
        estimate(u,'all','personal','past')
    for name,mask in [('all',u.valid),('remote',u.remote),('from_later',u.remote&u.side),('from_earlier',u.remote&~u.side)]:
        if d['X'].shape[1]==12 and name!='all':continue
        a=u[mask]
        if name!='all':
            estimate(a,name)
            if isPEERS:estimate(a,name,'lexical')
            if tag=='delayed':estimate(a,name,'personal')
        if len(a) and a.h.sum()>=12:
            for strict in ([False,True]if name=='all'else [False]):follow.extend(continuation(a,tag,name,strict))
    sc=lambda label:raw.get((label,'plain','position'))
    if sc('from_later')and sc('from_earlier'):
        diff.append(dif(sc('from_later'),sc('from_earlier'),'back_minus_forward'))
        fx.append(dict(**{k:v for k,v in combine([sc('from_later'),sc('from_earlier')],tag,'balanced_side').items()if k!='subset'},contrast='balanced_side',slope='plain',controls='position'))
    if isPEERS:
        # Same strict geometry and coefficient for distant study pairs.
        far=remote_far(d,tag)
        estimate(far,'remote_distant')
        if sc('remote_distant'):diff.append(dif(sc('remote'),sc('remote_distant'),'adjacent_minus_distant'))
    for rows,name in [(xo,'balanced'),(support,'support'),(fx,'conditional'),(follow,'continuation'),(diff,'differences')]:
        if rows:pd.DataFrame(rows).to_csv(R/('ord_'+tag+'_'+name+'.csv'),index=False)
    q=pd.DataFrame(fx)
    print(tag,q[['contrast','slope','n','strong','est','lo','hi']].round(4).to_string(index=False),flush=True)
    return raw
def main():
    import sys
    key=sys.argv[1] if len(sys.argv)>1 else 'peers'
    if key in ['peers','all']:
        analysis('delayed');analysis('immediate')
    if key in ['online','all']:
        outcomes={f'paz{k}{m}{l}':analysis(f'paz{k}{m}{l}')for k in [1,2]for m in ['v','a']for l in [12,24]}
        summary=[]
        for group in ['paz1','paz2']:
            for sub in ['all','visual','auditory','12','24']:
                cases=[v for k,v in outcomes.items()if k.startswith(group) and (sub=='all'or sub=='visual'and k[4]=='v'or sub=='auditory'and k[4]=='a'or sub in ['12','24']and k.endswith(sub))]
                for label in [('all','plain','position'),('trim_last2','plain','position'),('all','lexical','position'),('from_later','plain','position'),('from_earlier','plain','position')]:
                    if all(label in y for y in cases):
                        row=combine([z[label]for z in cases],group,sub);row.update(analysis=label[0],controls=label[1]);summary.append(row)
        z=pd.DataFrame(summary)
        z.to_csv(R/'ord_online_summary.csv',index=False)
        print(z[(z.subset=='all')].round(5).to_string(index=False))
if __name__=='__main__':main()
