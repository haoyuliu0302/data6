"""Transport entry coefficients and compare list-level outcomes on the same pair support."""
from entry_models import *
def transfer_data():
    index_file=C/'transfer_index.npy'
    if index_file.is_file():idx=np.load(index_file)
    else:idx=transfer.prior_codes()
    transfer.prior_codes=lambda:idx
    d,orig=transfer.prepare()
    ids=np.unique(idx[idx>=0]);main=np.load(C/'short_TS.npz')
    np.testing.assert_array_equal(main['coef'][ids],orig)
    base=quick('ext1');q=(d['pre']==0)
    d={k:v[q]for k,v in d.items()}
    assert len(d['X'])==5214 and len(ids)==126 and len(np.unique(d['person']))==126
    batch=[];test=[];_,A,G,_=norms(True);F=directed(True)
    for j,k in enumerate(ids):
        ref=(base['person']==main['which'][k])&(base['session']<3)
        z={key:v[d['person']==j]for key,v in d.items()}
        lo={f:np.concatenate([base[f][ref],z[f]])for f in ['X','rank','session']}
        lo['person']=np.zeros(len(lo['X']),dtype='int32')
        test.append(expanded(lo,0,A,G,F,False,3))
        batch.append(z)
    assert np.array_equal(np.vstack([b['X']for b in batch]),d['X'])
    return d,batch,test,ids
def extend_kernel(b,p,A,G,F,mode):
    u,t=kernels(b,p,A,G)
    x=b['X'];n,L=x.shape
    out,inc,fw,bw=signals(x,A,F)
    assoc=F[x[:,:,None],x[:,None,:]].astype('float64')
    mult=assoc*p[65]+assoc.transpose(0,2,1)*p[66]+(p[67]*out.astype(float)+p[68]*inc.astype(float))[:,None,:]
    j=np.arange(L);right=j[None,:]-j[:,None]==1
    mult+=right[None,:,:]*bw[:,None,:]*p[69]
    if mode==1:mult+=(p[70]*fw.astype(float)+p[71]*bw.astype(float))[:,None,:]
    u*=np.exp(mult)
    fact=np.ones((n,L,4))
    if mode==2:
        fact[:,:,1]=np.exp(p[70]*fw.astype(float));fact[:,:,2]=np.exp(p[71]*bw.astype(float))
        fact[:,:,3]=fact[:,:,1]*fact[:,:,2]
    return u,t,fact
def verify_choice(z,b,p,mode,u,t,fact):
    check=entry_run(z,p,mode,True)[2][:,0]
    vals=[]
    for k,rank in enumerate(b['rank']):
        idx=np.flatnonzero(rank>0);order=idx[np.argsort(rank[idx])]
        live=set(range(len(rank)))
        for a,v in enumerate(order[:-1]):
            live.remove(v);nxt=order[a+1]
            if len(live)<2 or rank[nxt]!=rank[v]+1:continue
            av=sorted(live);scores=u[k,v,av].copy()
            if a>0 and rank[v]==rank[order[a-1]]+1:scores*=t[k,order[a-1],av]
            for j,h in enumerate(av):scores[j]*=fact[k,h,int(h+1 in live)+2*int(h-1 in live)]
            prob=(1-p[64])*scores[av.index(nxt)]/scores.sum()+p[64]/len(av)
            vals.append(-np.log2(prob))
    np.testing.assert_allclose(vals,check,rtol=4.e-6,atol=1.e-6)
def metric(value,who):
    e=value.mean();z=np.bincount(who,weights=value-e)/len(value)
    n=np.unique(who).size
    return coef_record(e,np.sqrt(z@z*n/(n-1)),n)
def present(q,r,i,j,K):
    f=q[:,r,i];s=q[:,r,j];hit=(f>0)&(s>0);reach=(f>0)|(s>0)
    a=np.minimum(np.where(f>0,f,90),np.where(s>0,s,90))
    open0=a<K[None,r]
    return {k:v.mean(0)for k,v in dict(any=reach,both=hit,joined=hit&(np.abs(f-s)==1),
        terminal=reach&~open0,eligible=open0,earlier=open0&(a==f),later=open0&(a==s)).items()}
def compare_list(mode=0,source='short',reps=128):
    sh=source!='bridge';_,A,G,_=norms(sh);F=directed(sh);name=models[mode]
    if source=='transfer':
        d,batch,test,ids=transfer_data()
        params=np.load(C/('short_entry_'+name+'.npz'))['coef'][ids]
        pred=choices(test,params,mode,name)
        support=[]
    else:
        base,phase,batch,d,_,_,*_=setup(sh)
        params=np.load(C/(base+'_entry_'+name+'.npz'))['coef']
        test=[];pred=None;cut=3 if sh else 11
        for b in batch[:3]:test.append(expanded(quick(b['origin']),b['id'],A,G,F,False,cut))
    row,i,j,pairs,h=makepairs(d,A,.70,external=sh)
    same=(j-i==1)&h;people=d['person'][row[same]]
    n,L=d['X'].shape
    assert len(batch)==len(params)
    start=0;hit0=np.zeros((n,L,L),'uint16');adj0=np.zeros_like(hit0)
    allpaths=np.zeros((reps,n,L),dtype='int8')
    for k,(p,b)in enumerate(zip(params,batch)):
        l=len(b['X']);sl=slice(start,start+l);start+=l
        u,t,fact=extend_kernel(b,p,A,G,F,mode)
        if k<3:verify_choice(test[k],b,p,mode,u,t,fact)
        rank=b['rank'];eps=np.full(l,p[64])
        first=np.repeat(np.where(rank>0,rank,9999).argmin(1)[:,None],reps,axis=1).astype('int8')
        size=np.repeat((rank>0).sum(1)[:,None],reps,axis=1).astype('int8')
        paths=np.zeros((reps,l,L),dtype='int8')
        libentry.entry_chain(l,L,reps,reps,612612+9367*k,ptr(u),ptr(t),ptr(eps),ptr(first),ptr(size),ptr(hit0[sl]),ptr(adj0[sl]),ptr(paths),ptr(fact))
        assert (hit0[sl].sum((1,2))==(size.astype(int)**2).sum(1)).all()
        assert np.array_equal((paths>0).sum(axis=2),size.T)
        allpaths[:,sl,:]=paths
    obs=cleanrank(d['rank']);K=(obs>0).sum(1);raw=[]
    assert start==n
    x=present(obs[None],row[same],i[same],j[same],K)
    y=present(allpaths,row[same],i[same],j[same],K)
    both=hit0[row,i,j]/reps;joined=(adj0[row,i,j]+adj0[row,j,i])/reps
    np.testing.assert_array_equal(both[same],y['both'])
    np.testing.assert_array_equal(joined[same],y['joined'])
    for k in x:
        raw.append(dict(task=source,model=name,metric=k,scale='adj_strong',observed=x[k].mean(),predicted=y[k].mean(),n=len(x[k]),**metric(x[k]-y[k],people)))
    # Earlier member first given at least one further output. Ratio-of-totals uncertainty.
    for v in ['earlier','joined']:
        el=[];vec=[]
        for a in (x,y):
            val=a[v].sum()/a['eligible'].sum();el.append(val)
            vec.append((a[v]-val*a['eligible'])/a['eligible'].sum())
        infl=np.bincount(people,weights=vec[0]-vec[1]);ng=len(np.unique(people))
        raw.append(dict(task=source,model=name,metric=v+'_given_eligible',scale='adj_strong',observed=el[0],predicted=el[1],n=len(people),**coef_record(el[0]-el[1],np.sqrt(infl@infl*ng/(ng-1)),ng)))
    if source!='transfer':
        factors=sc.describe([pairs,row,(i*L+j).astype('int32')])
        origin=sc.center(same.astype(float),factors);weight=origin/(origin@same)
        real=((obs[row,i]>0)&(obs[row,j]>0)).astype('float64')
        seq=real*(np.abs(obs[row,i]-obs[row,j])==1)
        for tag,a,b in [('both',real,both),('joined',seq,joined),('apart',real-seq,both-joined)]:
            infl=np.bincount(d['person'][row],weights=weight*(sc.center(a-b,factors)-origin*(weight@(a-b))))
            ng=len(infl)
            raw.append(dict(task=source,model=name,metric=tag,scale='adjusted',observed=weight@a,predicted=weight@b,n=len(a),**coef_record(weight@(a-b),np.sqrt(infl@infl*ng/(ng-1)),ng)))
    return raw,pred
def main(src):
    rows=[];scores=[]
    for mode,name in enumerate(models):
        tbl,score=compare_list(mode,src)
        if score is not None:scores.append(score)
        rows.extend(tbl)
        print(src,name,[(r['metric'],round(r['est']*100,2)) for r in tbl],flush=True)
    if scores:
        t=report_choices(pd.concat(scores),src);t.to_csv(R/'entry_score_transfer.csv',index=False)
        print(t[['scope','model','base','trials','est','lo','hi']].round(5).to_string(index=False),flush=True)
    pd.DataFrame(rows).to_csv(R/('entry_replay_'+src+'.csv'),index=False)
if __name__=='__main__':
    for task in (sys.argv[1:]or ['short','transfer','bridge']):main(task)
