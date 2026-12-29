"""Only study conditions and presented words. Freeze before scoring test output."""
from pathlib import Path
import re,json,zipfile,numpy as np,pandas as pd,hashlib
P=Path(__file__).resolve().parents[1]
S=P/'sources';C=P/'local_penn';R=P/'results';V=P/'verify'
def stimulus(blob):
    s=blob.decode('utf8')
    a=re.search(r'"pres_words"\s*:\s*',s)
    assert a
    return json.JSONDecoder().raw_decode(s,a.end())[0]
def assemble():
 z=zipfile.ZipFile(S/'paz.zip');prefix=z.namelist()[0]
 d=pd.read_csv(z.open(prefix+'Data/recall_data.csv'),usecols=['subject','experiment','wrote_notes','list_num','modality','list_length','pres_rate'])
 d=d[d.wrote_notes.eq(0)].sort_values(['subject','list_num']).reset_index(drop=True)
 assert (d.groupby('subject').size()==18).all()and len(d)==(888+1469)*18
 assert d.groupby('subject').experiment.nunique().max()==1
 w=np.load(C/'ext_metrics.npz');idx={v:i for i,v in enumerate(w['words'])}
 x=np.full((len(d),24),-1,dtype=np.int32);missing=0;names=set(z.namelist())
 for num,subj in enumerate(d.subject.unique()):
    path=prefix+'Data/data/'+str(subj)+'.json'
    if path not in names: missing+=1;continue
    study=stimulus(z.read(path))
    assert len(study)==18
    for q,row in enumerate(study):
        k=18*num+q;L=int(d.list_length.iat[k])
        x[k,:L]=[idx.get(str(v).strip().upper(),-2)for v in row[:L]]
 assert missing==0,missing
 assert (x==-2).sum()==0,int((x==-2).sum())
 print('participants',d.subject.nunique(),'lists',len(d),'pool',len(np.unique(x[x>=0])),flush=True)
 ids=pd.factorize(d.subject,sort=False)[0]
 out=dict(person=ids.astype('int32'),exp=d.experiment.to_numpy().astype('int8'),list=d.list_num.to_numpy().astype('int8'),
   audio=d.modality.eq('a').to_numpy(),length=d.list_length.to_numpy().astype('int8'),pace=d.pres_rate.to_numpy().astype('int16'),X=x)
 np.savez_compressed(C/'paz_layout.npz',**out)
 A=w['assoc']
 t=[]
 for (phase,mod,L),g in d.groupby(['experiment','modality','list_length']):
    y=x[g.index,:L];p=ids[g.index]
    assert (np.diff(np.sort(y,axis=1),axis=1)>0).all()
    a=A[y[:,:-1],y[:,1:]]
    l=a>.70
    t.append(dict(exp=phase,modality=mod,L=L,people=len(np.unique(p)),lists=len(y),high=int(l.sum()),possible=l.size,
            high_prop=l.mean(),seam_count=int(l[:,11].sum())if L==24 else 0))
 u=pd.DataFrame(t);u.to_csv(V/'paz_design.csv',index=False);print(u.to_string(index=False))
if __name__=='__main__':assemble()
