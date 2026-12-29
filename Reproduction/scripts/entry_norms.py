"""Make two small directional strength matrices for the auxiliary comparison."""
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parents[1]
C=P/'local_penn'
def generate():
 u=pd.read_csv(P/'sources'/'usf.txt',encoding='latin1',keep_default_na=False,skipinitialspace=True,usecols=[0,1,5],low_memory=False)
 u=u[u.FSG!='FSG'].copy();u['FSG']=pd.to_numeric(u.FSG)
 for key in ('word','ext'):
    a=np.load(C/(key+'_metrics.npz'))
    w=a['words'];v=set(w).intersection(u.CUE)
    ids={t:i for i,t in enumerate(w)}
    r=u[u.CUE.isin(v)&u.TARGET.isin(v)]
    M=np.zeros_like(a['assoc'])
    np.add.at(M,(r.CUE.map(ids).to_numpy(),r.TARGET.map(ids).to_numpy()),r.FSG.to_numpy())
    np.testing.assert_allclose(M+M.T,a['direct'],atol=1e-10)
    np.savez_compressed(C/(key+'_directed.npz'),F=M.astype('float32'))
    print(key,len(v),int((M>0).sum()),flush=True)
if __name__=='__main__':generate()
