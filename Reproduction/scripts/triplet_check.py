"""Qualitative check of within-group order, defined separately from PEERS."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
P=Path(__file__).resolve().parents[1];C=P/'local_penn';R=P/'results'
def build(unique):
    f=np.load(C/'triplets.npz')
    u=f['table'];X=f['positions'];F=f['F'];cover=f['covered'];nw=len(F)
    keep=u[:,0]==u[:,1]if unique else np.ones(len(u),bool)
    u=u[keep];X=X[keep]
    records=[];cov=[]
    for half in [0,1]:
        phase=u[:,3];mask=(phase==1)|(phase==2+half)
        for (person,signature,trial,c,*pos),x in zip(u[mask],X[mask]):
            s=slice(3*half,3*half+3)
            r=np.asarray(pos)[s];have=r!=9;z=x[s][have]
            n=int(have.sum());subset=int(have@[1,2,4])
            value=(float(np.argmin(r)==np.argmax(have))if n>=2 else np.nan)
            records.append(dict(person=person,uid=signature,half=half,trial=trial,related=int(c!=1),
                count=n,subset=subset,step=r.min(),lead=value))
            ab=np.zeros(nw+4)
            if n>=2:
                # The contrast between the earliest recalled study item and its recovered competitors.
                ab[z[0]]+=1
                np.add.at(ab,z[1:],-1./(n-1))
                ab[nw]=F[z[0],z[1:]].mean();ab[nw+1]=F[z[1:],z[0]].mean()
                ab[nw+2]=int(not cover[z[0]]);ab[nw+3]=1-cover[z[1:]].mean()
            cov.append(ab)
    return pd.DataFrame(records),np.asarray(cov)
def estimate(q,design,adjust=False):
    keys=['person','half','subset','step']
    group=q.groupby(keys)
    support=group.related.transform('nunique')==2
    v=q[support];ng=v.person.nunique()
    if ng<2:return dict(people=ng,eligible=len(q),overlap=len(v))
    cells=v.groupby(keys);a=v.related.to_numpy();y=v.lead.to_numpy()
    # Residualizing the indicator gives the prespecified harmonic overlap weights.
    z=a-cells.related.transform('mean').to_numpy();ys=y-cells.lead.transform('mean').to_numpy()
    x=z.copy();r=ys.copy()
    if adjust:
        M=design[v.index];groups=cells.ngroup().to_numpy()
        G=np.zeros((groups.max()+1,M.shape[1]));np.add.at(G,groups,M)
        A=M-(G/np.bincount(groups)[:,None])[groups]
        C0=np.column_stack([z,ys])
        proj=C0-A@np.linalg.lstsq(A,C0,rcond=1e-9)[0];x=proj[:,0];r=proj[:,1]
    if x@x<1e-6:return dict(people=ng,eligible=len(q),overlap=len(v))
    beta=(x@r)/(x@x)
    infl=np.bincount(v.person.to_numpy(),weights=x*(r-beta*x)/(x@x))
    se=np.sqrt(infl@infl*ng/(ng-1));h=t.ppf(.975,ng-1)*se
    mu1=z@(a*y)/(z@z);mu0=-z@((1-a)*y)/(z@z)
    if not adjust:assert abs(beta-(mu1-mu0))<1e-9
    return dict(people=ng,eligible=len(q),overlap=len(v),matched_strata=cells.ngroups,weight=x@x,
        related=mu1 if not adjust else np.nan,control=mu0 if not adjust else np.nan,
        est=beta,se=se,lo=beta-h,hi=beta+h)
def main():
    report=[];details=[];bounds=[]
    for only in [False,True]:
        df,D=build(only)
        for half in [0,1,2]:
            h=df[df.half==half]if half<2 else df
            ambig=[]
            for rel in [0,1]:
                w=h[h.related==rel]
                details.append(dict(distinct=only,half=half,related=rel,n=len(w),**{'n'+str(n):int((w['count']==n).sum())for n in range(4)},
                    people=w.person.nunique(),earliest=w.lead.mean(),ineligible=w.lead.isna().mean()))
                ambig.append((w.lead.fillna(0.).mean(),w.lead.fillna(1.).mean()))
            bounds.append(dict(distinct=only,half=half,lo=ambig[1][0]-ambig[0][1],hi=ambig[1][1]-ambig[0][0]))
            good=h[h['count']>=2]
            for name,g in [('exact',good),('word_adjusted',good),('adjacent_two',good[good.subset.isin([3,6])])]:
                report.append(dict(distinct=only,half=half,variant=name,**estimate(g,D,name=='word_adjusted')))
    for name,rows in [('triplet_counts',details),('triplet_bounds',bounds),('triplet_matched',report)]:
        tab=pd.DataFrame(rows);tab.to_csv(R/(name+'.csv'),index=False)
        print(tab[~tab.distinct].round(4).to_string(index=False))
if __name__=='__main__':main()
