"""Access the public Experiment 2 scoring file. Discard IDs, typed responses and metadata.
Join groupings by presented conditions and trial number only. No inference about identity.
"""
from pathlib import Path
import io,json,zipfile
from collections import Counter,defaultdict
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1];SRC=P/'sources';C=P/'local_penn'
def prepare():
    z=zipfile.ZipFile(SRC/'peled_raw_data.zip')
    blocks=[]
    for filename in z.namelist():
        u=pd.read_csv(io.BytesIO(z.read(filename)),encoding='utf-8-sig',usecols=['memory words','trial','memoryCondition']).dropna(subset=['memory words'])
        b=u[u.trial>=4].set_index('trial').sort_index()
        assert len(b)==60 and b.index.is_unique
        blocks.append(b)
    a=pd.read_csv(SRC/'peled_confusionMatrix.csv')
    assert not a.duplicated(['participant','trial']).any()
    X=[];nmap=Counter();signatures={};allrows=[];trip=defaultdict(set)
    for k,(_,q)in enumerate(a.groupby('participant',sort=False)):
        q=q.sort_values('trial')
        ok=[b.loc[q.trial]for b in blocks if np.array_equal(b.loc[q.trial,'memoryCondition'],q.memoryCondition)]
        nmap[len(ok)]+=1
        assert ok and len(set(tuple(f['memory words']) for f in ok))==1
        x0=[json.loads(s)for s in ok[0]['memory words']]
        for x,c in zip(x0,q.memoryCondition):
            if c>1:
                t=x[:3]if c==2 else x[3:]
                trip[tuple(sorted(t))].add(tuple(t))
        X+=x0
        rows=q[['trial','memoryCondition']+['presented_'+str(j)for j in range(1,7)]].fillna(9).astype(int).to_numpy()
        for task in rows[:,2:]:
            s=task[task!=9];assert len(set(s))==len(s)and set(s)<=set(range(1,7))
        sig=(rows.tobytes(),tuple(map(tuple,x0)))
        uniq=signatures.setdefault(sig,k)
        allrows.append(np.column_stack([np.full(len(q),k),np.full(len(q),uniq),rows]))
    table=np.vstack(allrows)
    assert len(table)==len(a)
    choices=sorted(set(t for li in X for t in li))
    ix={w:i for i,w in enumerate(choices)}
    ids=np.array([[ix[w]for w in row]for row in X],dtype='int16')
    z=pd.read_csv(SRC/'usf.txt',encoding='latin1',keep_default_na=False,skipinitialspace=True,usecols=[0,1,5],low_memory=False)
    z=z[z.FSG!='FSG'].copy();z['FSG']=pd.to_numeric(z.FSG)
    codes={w.upper():i for w,i in ix.items()}
    assert len(codes)==len(choices)
    direct=np.zeros((len(ix),len(ix)))
    covered=np.array([w.upper()in set(z.CUE.unique())for w in choices])
    a0=z[z.CUE.isin(codes)&z.TARGET.isin(codes)]
    np.add.at(direct,(a0.CUE.map(codes),a0.TARGET.map(codes)),a0.FSG)
    print(len(table),len(allrows),len(signatures),nmap,len(trip),Counter(len(x) for x in trip.values()),len(choices),int(covered.sum()),flush=True)
    np.savez_compressed(C/'triplets.npz',table=table.astype('int16'),positions=ids,F=direct,covered=covered,
              groups=np.array([len(g)for g in trip.values()],dtype='int16'))
if __name__=='__main__':prepare()
