"""Structure-based partition for the paired-words question. No recall outcomes."""
from penn_design import *
def base():
 z=zipfile.ZipFile(D/'peersBehavior.zip');files=names(z);cases=sorted({ids(p)[0]for p in files})
 return z,files,cases
def eligibility():
 s=pd.read_pickle(C/'layout.pkl');s=s[s.usual&s.session.lt(23)]
 g=s.groupby(['person','session'])
 v=g.agg(post=('post','sum'),single=('post','min'),one=('post','max'),low=('retention','min'),high=('retention','max'),total=('retention','count'),gap=('gap','min'),size=('L','size')).reset_index()
 # Include all correctly timed repeated-word-pool sessions with 24 post-list distraction and test markers.
 good=(v.single==1)&(v.one==1)&(v.total==24)&(v['size']==24)&(v.gap>0)
 return v[good].copy()
def split_by_person():
 z,files,cases=base();v=eligibility()
 key=v.groupby('person').size().rename('usable').reset_index()
 # Order within amount-of-exposure groups by a fixed digest; alternate assignment, no IDs released.
 key['rank']=key.person.map(lambda i:hashlib.sha256(('pairspacing-20261226-v1/'+cases[i]).encode()).hexdigest())
 key=key.sort_values(['usable','rank'],ascending=[False,True]).reset_index(drop=True)
 key['phase']=np.where(key.index%2==0,'development','validation')
 tab=v.merge(key[['person','phase']],on='person',validate='many_to_one')
 tab[['person','session','phase']].to_csv(C/'pair_split.csv',index=False)
 print(tab.groupby('phase').agg(people=('person','nunique'),sessions=('person','size'),maxdelay=('high','max'),mindelay=('low','min')))
 return tab
def layout_for(phase):
 tt=pd.read_csv(C/'pair_split.csv');u=tt[tt.phase.eq(phase)].copy()
 s=pd.read_pickle(C/'layout.pkl').merge(u,on=['person','session'],how='inner').sort_values(['person','session','L']).reset_index(drop=True)
 assert (s.usual&s.whole).all()
 return s
def norms(external=False):
 m=np.load(C/('ext_metrics.npz' if external else 'word_metrics.npz'))
 return {w:i for i,w in enumerate(m['words'])},m['assoc'],m['glove'],m['direct']
def presentation(s):
 ids,A,G,D0=norms()
 return np.array([[ids[k]for k in w]for w in s.words],dtype=np.int32)
def inspect(phase):
 s=layout_for(phase);X=presentation(s)
 ids,A,G,D0=norms();n=len(A);i,j=np.triu_indices(24,1)
 mats=[]
 for lag,mask in [('adjacent',j-i==1),('far',j-i>=6),('gap2',j-i==2)]:
    b=np.bincount((X[:,i[mask]]*n+X[:,j[mask]]).ravel(),minlength=n*n).reshape(n,n)
    mats.append(b+b.T)
 stats=[]
 for name,cond in [('USF_high',A>.7),('USF_low',A<.14),('GloVe_high',G>.5),('USF_direct',D0>=.10)]:
    q=np.triu(cond,1)
    a,b,w=map(lambda r:r[q],mats);both=(a>0)&(b>0)
    stats.append(dict(phase=phase,material=name,people=s.person.nunique(),sessions=len(s)//24,lists=len(s),adjacent=a.sum(),far=b.sum(),lag2=w.sum(),pairs_observed_both=both.sum(),adj_matched=a[both].sum(),far_matched=b[both].sum()))
 return stats
if __name__=='__main__':
 split_by_person()
 o=pd.DataFrame(inspect('development')+inspect('validation'));print(o.to_string(index=False))
 o.to_csv(R/'pairs_structure.csv',index=False)
