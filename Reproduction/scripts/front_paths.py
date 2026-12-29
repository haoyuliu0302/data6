"""Terminal sequence accounting and uncertainty. All lists are denominators except explicitly labeled conditional summaries."""
from end_start import *
def assign(r,subj,high,ok):
    ids=subj
    early=(r[:,-2]==1).astype(float);late=(r[:,-1]==1).astype(float)
    at2=(r[:,-1]==2);lateever=(r[:,-1]>0).astype(float)
    word2=early*at2
    rest=at2.astype(float)-word2
    third=(r[:,-1]>2).astype(float)
    assert np.array_equal(late+word2+rest+third,lateever)
    out={}
    def put(name,v,psi):
        out[name]=(v,pd.Series(psi[ok]).groupby(ids[ok]).sum())
    for lab,sel in [('h',high&ok),('w',~high&ok)]:
        n=sel.sum()
        for name,y in [('pen',early),('last',late),('both_last',early+late),('pen_then_last',word2),('other_then_last',rest),('third_plus',third),('last_by_two',late+at2),('second',at2.astype(float)),('last_ever',lateever)]:
            val=y[sel].mean();e=sel*(y-val)/n
            put(lab+'_'+name,val,e)
        p=early[sel].sum()
        if p<3:return {}
        q=word2[sel].sum()/p;put(lab+'_follow',q,sel*(word2-early*q)/p)
        v=(early[sel]+late[sel]).sum()
        t=p/v;put(lab+'_q',t,sel*(early-(early+late)*t)/v)
    for name in ['pen','last','both_last','pen_then_last','other_then_last','third_plus','last_by_two','second','last_ever','follow','q']:
        a=out['h_'+name];b=out['w_'+name]
        out['diff_'+name]=(a[0]-b[0],a[1]-b[1])
    for tag,s1,s2 in [('start_component','pen','follow'),('follow_component','follow','pen')]:
        delta,inf=out['diff_'+s1]
        u=out['h_'+s2];v=out['w_'+s2]
        mid=(u[0]+v[0])/2.
        out[tag]=(delta*mid,inf*mid+delta*(u[1]+v[1])/2.)
    np.testing.assert_allclose(out['start_component'][0]+out['follow_component'][0],out['diff_pen_then_last'][0],atol=1.e-9)
    assert abs((out['start_component'][1]+out['follow_component'][1]-out['diff_pen_then_last'][1]).values).max()<1e-9
    return out
def merge_items(tbls):
    common=set.intersection(*[set(q.keys())for q in tbls])
    return {key:(np.mean([q[key][0]for q in tbls]),pd.concat([q[key][1]for q in tbls],axis=1).fillna(0).mean(1))for key in sorted(common)}
def evaluate():
 m=definitions();summ=[]
 for lev in ['all','clean','original','weak_previous','word2vec']:
    for k in ['immediate','delayed','paz1','paz2','random','E2_0','E2_8','E2_16']:
        if lev=='word2vec'and not k.startswith('paz'):continue
        if lev not in ('all','clean')and k.startswith('E2'):continue
        keys=[f'{k}{letter}{n}'for letter in ['v','a']for n in [12,24]]if k.startswith('paz')else [k]
        batch=[];ns=[]
        for name in keys:
            d=load_task(name);h,u=wmask(d,m,lev)
            ns.append((int((u&h).sum()),int((u&~h).sum())))
            q=assign(d['rank'],d['person'],h,u)
            batch.append(q)
        if any(not x for x in batch):continue
        whole=merge_items(batch)
        for key,result in [(k,whole)]+(list(zip(keys,batch))if len(batch)>1 else []):
            n1,n0=np.sum(ns,axis=0)if key==k else ns[keys.index(key)]
            for lab,(mu,psi)in result.items():
                summ.append(dict(task=key,scope=lev,metric=lab,n_strong=n1,n_weak=n0,**point(mu,psi.to_numpy())))
 f=pd.DataFrame(summ)
 miss=f.se.lt(1e-12);f.loc[miss,['se','lo','hi','p']]=np.nan
 f['status']=np.where(miss,'degenerate empirical scores, uncertainty unavailable','estimated')
 f.to_csv(R/'onsets.csv',index=False)
 print(f[(f.scope=='all')&f.task.isin(['immediate','delayed','paz1','paz2','random'])&f.metric.isin(['diff_last','diff_last_ever','diff_pen_then_last','diff_last_by_two','start_component','follow_component'])][['task','metric','est','lo','hi']].round(5).to_string(index=False))
if __name__=='__main__':evaluate()
