"""External behavioral target. Uses no fitted model. Predefined levels of control."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
from new_data import C,R
def load(tag):
 with np.load(C/(tag+'.npz'),allow_pickle=False)as f:return {k:f[k] for k in f.files}
def residual(x,keys,tol=2e-10):
    maps=[np.unique(v,return_inverse=True,return_counts=True)[1:]for v in keys]
    y=np.asarray(x,dtype=float).copy()
    for i in range(3200):
        diff=0.
        for g,n in maps:
            u=np.bincount(g,weights=y)/n;diff=max(diff,np.abs(u).max())
            y-=u[g]
        if diff<tol:return y
    raise ArithmeticError('FWL failed to converge')
def point(mean,psi):
    n=len(psi);se=(psi@psi*n/(n-1.))**.5;h=t.ppf(.975,n-1)*se
    return dict(est=mean,se=se,lo=mean-h,hi=mean+h,p=2*t.sf(abs(mean/se),n-1)if se>0 else np.nan,clusters=n)
def cluster(y,g):
    ix=np.unique(g,return_inverse=True)[1]
    return np.bincount(ix,weights=y)
def gap(y,person):
    u=np.asarray(y).astype(float);avg=u.mean()
    return point(avg,cluster((u-avg)/len(u),person))
def entry_obs(d):
    x=d['X'];raw=d['rank'];n,L=x.shape
    rank=np.where(raw>0,raw,9999)
    left=rank[:,:-1];right=rank[:,1:]
    first=np.minimum(left,right)
    row,i=np.where((first>1)&(first<9999))
    moment=first[row,i]
    prevs=raw[row]==moment[:,None]-1
    valid=prevs.any(1);prior=prevs[valid].argmax(1)
    row=row[valid];i=i[valid];moment=moment[valid];j=i+1
    pos=(rank[row]<=moment[:,None]).sum(1)
    assert min(pos)>=2 and max(pos)<L
    assert np.all(raw[row,prior]+1==moment)
    a=x[row,i].astype('int64');b=x[row,j].astype('int64')
    w=load('ext_metrics');usf=w['assoc'];v=load('author_was')['similarity'];A=usf[a,b]
    r=pd.DataFrame(dict(row=row,j=i,subject=d['person'][row],included=d['included'][row],
        task=d['condition'][row],studied=i,prev=prior,slotpos=i*L+prior,
        output=pos,early=a,late=b,earlier=(rank[row,i]<rank[row,j]).astype(float),
        pair=np.minimum(a,b)*len(usf)+np.maximum(a,b),association=A,author=v[a,b],glove=w['glove'][a,b],direct=w['direct'][a,b],
        far=(np.minimum(np.abs(prior-i),np.abs(prior-j))>=6),last=pos==(raw[row]>0).sum(1)))
    return r
def fit_sample(r,tag,signal,label='primary',extra=True):
    y=r.earlier.to_numpy();x=np.asarray(signal).astype(float)
    g=r.subject.to_numpy();h=r.pair.to_numpy()
    keys=[r[v].to_numpy()for v in ['subject','early','late','slotpos','output']]
    if extra:keys.append(r.task.to_numpy())
    x0=residual(x,keys);y0=residual(y,keys);w=x0/(x0@x0)
    beta=w@y0;u=w*(y0-x0*beta)
    bysubject=point(beta,cluster(u,g));byword=point(beta,cluster(u,h))
    cross=point(beta,cluster(u,g*(1+h.max())+h))
    twose=np.sqrt(max(0,bysubject['se']**2+byword['se']**2-cross['se']**2))
    radius=twose*t.ppf(.975,min(bysubject['clusters'],byword['clusters'])-1)
    binary=len(np.unique(x))==2
    vals=dict(dataset=tag,test=label,n=len(x),n_lists=r.row.nunique(),**bysubject,n_lex=byword['clusters'],word_lo=byword['lo'],
        word_hi=byword['hi'],two_way_lo=beta-radius,two_way_hi=beta+radius,info=x0@x0,largest_weight=np.abs(w).max())
    if binary:
        strong=(x>0);vals.update(high=int(strong.sum()),n_high_person=len(np.unique(g[strong])),n_high_lex=len(np.unique(h[strong])),
          observed_high=y[strong].mean(),observed_low=y[~strong].mean(),low=int((~strong).sum()))
    return vals
def study(d,tag):
    e=entry_obs(d);z=e[e.included];tab=[]
    idx=[('primary',z,'association',.7,.14),('demographic',e,'association',.7,.14),('author',z,'author',.7,.14),
         ('glove',z,'glove',.5,.15),('direct',z,'direct',.1,0.),('remote',z[z.far],'association',.7,.14)]
    idx += [(label,z[z.task==k],'association',.7,.14)for k,label in enumerate(['deep','shallow','none'],start=1)]
    for name,sub,col,hi,lo in idx:
        a=sub[col]
        high=a.ge(hi)if col=='direct'else a.gt(hi);low=a.eq(lo)if col=='direct'else a.lt(lo)
        valid=high|low
        tab.append(fit_sample(sub[valid],tag,high[valid],name))
    tab.append(fit_sample(z,tag,z.association,'continuous_per_unit'))
    f=pd.DataFrame(tab)
    f.to_csv(R/(tag+'_behavior.csv'),index=False)
    print(f[['test','n','high','n_high_person','observed_high','observed_low','est','lo','hi','two_way_lo','two_way_hi']].round(5).to_string(index=False),flush=True)
    return e
if __name__=='__main__':study(load('random_lists'),'random')
