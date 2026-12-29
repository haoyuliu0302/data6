"""Create a deterministic, balanced participant split from presentation metadata only."""
from penn_design import *
def split():
 d=pd.read_pickle(C/'layout.pkl')
 pool=set((R/'penn_words.txt').read_text(encoding='utf8').splitlines())
 z=zipfile.ZipFile(D/'peersBehavior.zip');files=names(z);cases=sorted({ids(p)[0]for p in files})
 s=d[d.session==23].copy()
 s['k']=s.words.map(lambda a:sum(w in pool for w in a))
 prior=d[d.usual].groupby('person').session.nunique()
 assert s.whole.all() and not s.usual.any() and s.person.nunique()==94 and len(s)==94*24
 assert s.groupby(['person','k']).size().eq(8).all()and set(s.k)=={8,12,16}
 assert s.groupby('person').pre.sum().eq(12).all()and s.post.eq(1).all()
 keys=sorted(s.person.unique(),key=lambda i:hashlib.sha256(('penn24-v1-6126|'+cases[i]).encode()).digest())
 plan=pd.DataFrame(dict(person=keys,phase=['explore']*47+['check']*47))
 plan.to_csv(C/'split.csv',index=False)
 z=s.merge(plan,on='person')
 y=z.explode('words');y['old']=y.words.isin(pool);y['slot']=y.groupby(['person','L']).cumcount()+1
 out=y.groupby(['phase','k','old']).agg(tokens=('slot','size'),people=('person','nunique'),words=('words','nunique'),meanpos=('slot','mean'),pre=('pre','mean'),listnum=('L','mean'))
 out.to_csv(R/'penn_split.csv')
 y.groupby(['phase','k','slot']).old.mean().to_csv(R/'penn_layout_positions.csv')
 z0=s.explode('words');print('crossed count',z0.groupby('words').k.nunique().value_counts().to_dict())
 print('observed complete prior sessions',prior.loc[keys].value_counts().to_dict())
 print(out.round(3).to_string())
 return plan
if __name__=='__main__':split()
