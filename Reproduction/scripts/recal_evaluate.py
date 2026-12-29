"""Unconditional diagnostics first, then post-lock AB/W/BC evaluation for all five ranks. No outcome-based selection."""
from recalibrate import *
from move_design import groups
from b1_entry import point,cluster
def one_round(job):
    lib,f,q,ids,seed=job
    pack=inputs(f,ids,seed)
    return solve(lib,pack,q,True)[1]
def simulate(f,pars,rank,draws,pool,lib):
    output=np.zeros((draws,len(f['fold']),8,12),dtype='int16')
    for m in [0,1]:
        for k in [0,1]:
            ids=np.flatnonzero((f['fold']==k)&(f['audio']==m))
            assert len(ids)>0 and np.all(np.isfinite(pars[m,k,rank]))
            jobs=[(lib,f,pars[m,k,rank],ids,87126031+131071*i) for i in range(draws)]
            output[:,ids,:,:]=np.stack(list(pool.map(one_round,jobs))).reshape(draws,len(ids),8,12)
    return output.reshape(draws,-1,12)
def by_group(z,g,who):
    x=np.column_stack([(z[:,i]==1).astype(float)for i in [-3,-2,-1]] +[(z[:,-2]>0).astype(float)])
    out={}
    for name,u in g.items():
        out[name]=x[u].mean(0)
    return out
def roles(label,Sims,X,hum,who,agg,partitions):
    a=np.load(C/'ext_metrics.npz')['assoc'];w=np.load(C/'extension_vectors.npz')['W']
    for source,U in [('norms',a),('word2vec',w)]:
        base=groups(X,U,0,'std'if source=='norms'else'word2vec')
        for part,take in partitions.items():
            masks={k:q&take for k,q in base.items()}
            sizes={k:int(v.sum())for k,v in masks.items()}
            h=by_group(hum,masks,who)
            pred=[by_group(s,masks,who)for s in Sims]
            for name,hi,lo in [('AB-W','AB','W'),('BC-W','BC','W'),('BC-AB','BC','AB')]:
                n=h[hi]-h[lo]
                runs=np.stack([v[hi]-v[lo]for v in pred])
                model=runs.mean(0)
                for j,col in enumerate(['A','B','C','everB']):
                    if part!='all'and j!=1:continue
                    def endpoint(u):return u[...,9+j]==1 if j<3 else u[...,10]>0
                    # Participant contributions to the observed minus predicted contrast, conditioning on parameters.
                    residual=endpoint(hum)-endpoint(Sims).mean(0)
                    psi=np.zeros(len(who))
                    for mult,lev in [(1,hi),(-1,lo)]:
                        ix=masks[lev];psi[ix]=mult*(residual[ix]-residual[ix].mean())/ix.sum()
                    influence=cluster(psi[take],who[take])
                    stats0=point(n[j]-model[j],influence)
                    agg.append(dict(model=label,source=source,part=part,position=col,contrast=name,runs=len(Sims),**sizes,
                                     observed=n[j],predicted=model[j],mcse=runs[:,j].std(ddof=1)/np.sqrt(len(Sims)),**stats0))
def run():
    f=study();lib=loadlib()
    v=np.load(C/'recal_locked.npz');pars=v['params']
    assert np.array_equal(f['fold'],v['fold'])
    sha=hashlib.sha256(pars.tobytes()).hexdigest()
    print('lock',sha,flush=True)
    x=f['presented'][f['actual12']];X=f['words'][x-1]
    hum=f['human'].reshape(-1,12);sim=f['sim'].reshape(-1,12,12);who=np.repeat(np.arange(len(f['fold'])),8)
    targets={'all':np.ones(len(who),bool),'visual':~f['audio'][who].astype(bool),'auditory':f['audio'][who].astype(bool)}
    for fld in [0,1]:targets['fold'+str(fld)]=f['fold'][who]==fld
    original=np.load(C/'cmr_printed.npy',mmap_mode='r')
    predictions={'published':np.stack([ranks(x,t[f['actual12']])for t in original])}
    with ThreadPoolExecutor(max_workers=6)as pool:
        for pos in range(5):
            key='rank'+str(pos+1);n=24 if pos==0 else 8
            predictions[key]=simulate(f,pars,pos,n,pool,lib)
            print('simulated',key,n,flush=True)
    # Save local audit arrays. Only numeric simulation outputs are stored.
    folder=P/'verify';folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'refitted_test_ranks.npz',**predictions)
    names=['spc_'+str(i+1)for i in range(12)]+['pfr_'+str(i+1)for i in range(12)]+['lag_minus2','lag_minus1','lag_plus1','lag_plus2','semantic']
    diag=[];curves=[];tests=[]
    for part,mask in targets.items():
        ht=stats(hum[mask],sim[mask])
        for key,y in predictions.items():
            values=np.stack([stats(z[mask],sim[mask])for z in y])
            mu=values.mean(0);loss=objective(mu,ht)
            errors=np.abs(mu-ht)
            for i,m in enumerate(names):
                curves.append(dict(model=key,part=part,quantity=m,human=ht[i],model_rate=mu[i],mcse=values[:,i].std(ddof=1)/np.sqrt(len(y))))
            diag.append(dict(model=key,part=part,runs=len(y),objective=loss[0],spc_mae=errors[:12].mean(),pfr_mae=errors[12:24].mean(),
                    final_pfr=mu[23],backward=mu[25],forward=mu[26],semantic_pct=mu[28],
                    backward_human=ht[25],forward_human=ht[26],semantic_human=ht[28],
                    **{b+'_scaled':v for b,v in zip(BLOCK,loss[1:])}))
    u=pd.DataFrame(diag);u.to_csv(R/'recal_evaluation.csv',index=False)
    pd.DataFrame(curves).to_csv(R/'recal_curves.csv',index=False)
    print(u[u.part.eq('all')].round(4).to_string(index=False),flush=True)
    for key,v in predictions.items():roles(key,v,X,hum,who,tests,targets)
    tab=pd.DataFrame(tests);tab.to_csv(R/'recal_role.csv',index=False)
    print(tab[(tab.source=='norms')&(tab.part=='all')&(tab.position=='B')].pivot(index='model',columns='contrast',values='predicted').round(4),flush=True)
    old=pd.read_csv(R/'move_cmr.csv')
    for r in tab.loc[tab.model.eq('published')&tab.part.eq('all')&tab.position.eq('B')].itertuples():
        sub=old[(old.model=='printed')&old.scope.eq('std' if r.source=='norms' else 'word2vec')&old.endpoint.eq('B')&old['compare'].eq(r.contrast)].iloc[0]
        np.testing.assert_allclose([r.observed,r.predicted,r.est,r.lo,r.hi],[sub.observed,sub.prediction,sub.est,sub.lo,sub.hi],atol=1e-10)
if __name__=='__main__':run()
