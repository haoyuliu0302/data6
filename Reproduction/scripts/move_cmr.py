"""Human and CMR2 first position and direct starts on identical 12-item lists.
No selection on recall and no estimates of model parameters."""
from move_design import *
def profile(v,g,p):
    entries={}
    for condition,mask in g.items():
        mean=v[mask].mean(axis=0)
        inf=(v-mean)*mask[:,None]/mask.sum()
        entries[condition]=(mean,inf)
    for contrast,h,w in CONTRASTS:
        a,b=entries[h],entries[w]
        entries[contrast]=(a[0]-b[0],a[1]-b[1])
    return entries
def cmrprofile():
    x,X,r,p=matched();a=load('ext_metrics')['assoc'];w=load('extension_vectors')['W']
    out=[];keys=['A','B','C','other','AorB','BorC','AthenB','BthenC','hitA','hitB','hitC']
    def stack(r):
        y=outcomes(r)
        return np.column_stack([y[k]for k in keys]).astype(float)
    H=stack(r)
    for name in CONFIG:
        sim=np.stack([stack(u)for u in paths(x,name)])
        for sc in (['std','word2vec','isolated']if name=='printed'else['std']):
            g=groups(X,w if sc=='word2vec' else a,0,sc)
            n={k:mask.sum()for k,mask in g.items()}
            h=profile(H,g,p);m=profile(sim.mean(0),g,p)
            byrep={lab:sim[:,mask,:].mean(1)for lab,mask in g.items()}
            for lab,i,j in CONTRASTS:byrep[lab]=byrep[i]-byrep[j]
            for lab in h:
                obs,hi=h[lab];pred,mi=m[lab]
                mc=byrep[lab].std(0,ddof=1)/np.sqrt(len(sim))
                assert np.allclose(byrep[lab].mean(0),pred)
                for col,k in enumerate(keys):
                    gap=point(obs[col]-pred[col],cluster((hi-mi)[:,col],p))
                    out.append(dict(model=name,scope=sc,**n,compare=lab,endpoint=k,reps=len(sim),
                                    observed=obs[col],prediction=pred[col],mc_se=mc[col],**gap))
    df=pd.DataFrame(out);df.to_csv(R/'move_cmr.csv',index=False)
    print(df[(df.model=='printed')&df.scope.eq('std')&df.endpoint.isin(['A','B','C'])][['compare','endpoint','observed','prediction','est','lo','hi','mc_se']].round(4).to_string(index=False))
def invariance(d,a):
    g=groups(d['X'],a)
    y=outcomes(d['rank']);p=d['person'];out={}
    # Aggregate odds among the two members versus other options. A pure early boost leaves late:outside fixed.
    for label in ['AB','BC']:
        e,l=label
        outside=~(y[e]|y[l])
        for key,first,second in [('late_out',y[l],outside),('early_out',y[e],outside),('early_late',y[e],y[l]),
                                 ('late_unpaired',y[l],y['C'if label=='AB'else'A'])]:
            high=g[label];low=g['W']
            u=[v&w for v,w in [(high,first),(high,second),(low,first),(low,second)]]
            n=[x.sum()for x in u]
            if min(n)==0:continue
            delta=np.log(n[0]*n[3]/(n[1]*n[2]))
            psi=sum(x/j*l for x,j,l in zip(u,n,[1,-1,-1,1]))
            out[label,key]=(delta,pd.Series(psi).groupby(p).sum())
    return out
def check():
    a=load('ext_metrics')['assoc']
    out=[]
    for lab in ['immediate','paz1','paz2','delayed','random']:
        entries={k:invariance(load_task(k),a)for k in split(lab)}
        if len(entries)==1:entries={'mean':list(entries.values())[0]}
        else:entries['mean']=merge_items(list(entries.values()))
        for unit,tab in entries.items():
            for (k,name),(v,q)in tab.items():
                info=point(v,q.to_numpy())
                c=t.ppf(1-.05/12,len(q)-1)*info['se']
                out.append(dict(task=lab,unit=unit,link=k,metric=name,**info,band6_lo=v-c,band6_hi=v+c))
    df=pd.DataFrame(out);df.to_csv(R/'move_odds.csv',index=False)
    print(df[(df.unit=='mean')&df.metric.eq('late_out')][['task','link','est','lo','hi','band6_lo','band6_hi']].round(3).to_string(index=False))
if __name__=='__main__':cmrprofile();check()
