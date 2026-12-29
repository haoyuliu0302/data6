"""Unconditional calibration first. Does not compute earlier-vs-later partner preference."""
from context_run import ranks,C,R,P
from collections import OrderedDict
from pathlib import Path
import numpy as np,pandas as pd,json
CONFIG=['printed','square','literal','mixed','modality','gaussian']
def matched():
    x=dict(np.load(C/'cmr_input.npz'));d=dict(np.load(C/'paz_scored.npz'))
    mark=(d['exp']==2)&(d['length']==12)
    X=d['X'][mark,:12];rank=d['rank'][mark,:12];sub=np.repeat(np.arange(len(x['audio'])),8)
    assert np.array_equal(sub,np.unique(d['person'][mark],return_inverse=True)[1])
    assert np.array_equal(x['words'][x['order'][x['actual12']][:,:12]],X)
    assert np.array_equal(x['audio'][sub],d['audio'][mark])
    return x,X,rank,sub
def paths(x,key):
    z=np.load(C/('cmr_'+key+'.npy'),mmap_mode='r')
    idx=x['actual12'];items=x['order'][idx][:,:12]+1
    for y in z: yield ranks(items,y[idx])
def describe(Rank,sim):
    r=Rank;L=12
    order=np.where(r>0,r,9999).argsort(axis=1)
    p=np.take_along_axis(r,order,axis=1)
    a,k=np.where((p[:,:-1]>0)&(np.diff(p,axis=1)==1))
    here=order[a,k];nxt=order[a,k+1]
    vals=dict(items=(r>0).mean(),count=(r>0).sum(1).mean(),first=(r[:,0]==1).mean(),last=(r[:,-1]==1).mean())
    for lag,label in [(-1,'backward'),(1,'forward')]:
        b=here+lag
        u=r[a,np.clip(b,0,L-1)]
        free=(b>=0)&(b<L)&((u==0)|(u>r[a,here]))
        vals[label]=((nxt==b)&free).sum()/free.sum()
    both=(r[:,1:]>0)&(r[:,:-1]>0)
    seq=both&(abs(np.diff(order.argsort(1),axis=1))==1)
    for k,g in [('strong',sim>.7),('weak',sim<.14)]:
        vals[k+'_successive']=seq[g].mean()
        vals[k+'_both']=both[g].mean()
        vals[k+'_reach']=((r[:,1:]>0)|(r[:,:-1]>0))[g].mean()
    return vals
def main():
 x,X,r,who=matched()
 W=np.load(C/'ext_metrics.npz')['assoc'];sim=W[X[:,:-1],X[:,1:]]
 baseline=describe(r,sim)
 rows=[dict(model='human',reps=1,**baseline)]
 curves=[]
 for name in CONFIG:
    if not(C/('cmr_'+name+'.npy')).exists()or not(R/('calibration_'+name+'.csv')).exists():continue
    z=pd.DataFrame([describe(q,sim) for q in paths(x,name)])
    rows.append(dict(model=name,reps=len(z),**z.mean().to_dict()))
    frame=pd.read_csv(R/('calibration_'+name+'.csv'))
    for metric,u in frame.groupby('metric'):
        target='archive'if metric.startswith('all')else 'behavior'
        delta=abs(u.value-u[target])
        curves.append(dict(model=name,metric=metric,target=target,mae=delta.mean(),maximum=delta.max(),
             correlation=np.corrcoef(u.value,u[target])[0,1],max_mcse=u.mcse.max()))
 a=pd.DataFrame(rows);b=pd.DataFrame(curves)
 print(a[['model','reps','items','forward','backward','strong_successive','weak_successive','strong_reach','weak_reach']].round(4).to_string(index=False))
 print(b[b.model=='printed'].round(4).to_string(index=False))
 a.to_csv(R/'context_macro.csv',index=False);b.to_csv(R/'context_diagnostics.csv',index=False)
if __name__=='__main__':main()
