"""Independent word norms. No participant responses. USF indexes are approximations, NOT the archive's WAS table."""
from penn_design import *
from scipy import sparse as sp
from scipy.sparse.linalg import eigsh
from numpy.linalg import norm
import gzip
def sim(v):
 v=v/np.maximum(norm(v,axis=1,keepdims=True),1e-11)
 return v@v.T
def main(external=False):
 if external:v=pd.read_pickle(C/'ext_layout.pkl')
 else:
    d=pd.read_pickle(C/'layout.pkl');v=d[d.session==23].copy()
 words=sorted(set(v.explode('words').words));assert len(words)>=864 if external else len(words)==864
 ids={w:i for i,w in enumerate(words)}
 u=pd.read_csv(D/'usf.txt',encoding='latin1',keep_default_na=False,skipinitialspace=True,usecols=[0,1,5],low_memory=False)
 u=u[u.FSG!='FSG'].copy();u['FSG']=pd.to_numeric(u.FSG)
 cues={w:i for i,w in enumerate(sorted(u.CUE.unique()))};print(len(cues),'cues',flush=True)
 q=u[u.TARGET.isin(cues)].copy()
 n=len(cues);idx=[cues.get(w,0)for w in words]
 sensor=np.array([w in cues for w in words]);print('cues missing',np.array(words)[~sensor][:20],flush=True)
 f=sp.csr_matrix((q.FSG.to_numpy(),(q.CUE.map(cues),q.TARGET.map(cues))),shape=(n,n))
 g=f+f.T;sem=g+g@g
 e,ev=eigsh(sem,k=400,which='LM',v0=np.random.default_rng(6126).normal(size=n),tol=1e-9)
 assoc=sim(ev[idx]*abs(e));direct=g[idx,:][:,idx].toarray()
 x=np.zeros((len(words),100))
 with gzip.open(D/'glove100.gz',mode='rt',encoding='utf-8')as h:
    next(h)
    for r in h:
        key,_,a=r.strip().partition(' ')
        if key.upper()in ids:x[ids[key.upper()]]=np.fromstring(a,sep=' ')
 known=(norm(x,axis=1)>0)
 print('embeddings',known.sum(),'missing:',np.array(words)[~known][:13],flush=True)
 glove=sim(x)
 for metric in (assoc,direct):metric[~sensor,:]=metric[:,~sensor]=0
 if external:
    np.savez_compressed(C/'ext_metrics.npz',words=words,assoc=assoc,glove=glove,direct=direct,sensor=sensor,known=known)
    return
 np.savez_compressed(C/'word_metrics.npz',words=words,assoc=assoc,glove=glove,direct=direct)
 oldset=set((R/'penn_words.txt').read_text(encoding='utf8').splitlines())
 a=np.array([[ids[w]for w in yy]for yy in v.words])
 p=np.array([w in oldset for w in words])[a]
 fresh=pd.DataFrame(dict(t=np.repeat(np.arange(len(v)),24),slot=np.tile(np.arange(24)+1,len(v)),K=np.repeat(p.sum(1),24),P=p.ravel()))
 for label,m in [('assoc',assoc),('glove',glove),('direct',direct)]:
    within=m[a[:,:,None],a[:,None,:]]
    within[:,np.arange(24),np.arange(24)]=-np.inf
    fresh[label]=within.max(2).ravel()
    pairs=within[:,np.arange(23),np.arange(1,24)]
    fresh[label+'_left']=np.concatenate([np.full((len(a),1),np.nan),pairs],axis=1).ravel()
    fresh[label+'_right']=np.concatenate([pairs,np.full((len(a),1),np.nan)],axis=1).ravel()
    print(label,'pair distribution',np.percentile(pairs,[1,50,95,99]).round(3))
 means=fresh.drop(columns='t').groupby(['P','K']).mean()
 print(means[['slot','assoc','glove','direct','assoc_left']].round(4))
 means.to_csv(R/'penn_word_balance.csv')
if __name__=='__main__':main(True)
