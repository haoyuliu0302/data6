"""Rebuild and validate the common semantic ruler if a local copy of the USF norms is supplied. Also report a separate published-matrix sensitivity."""
from move_design import *
from pathlib import Path
def rebuild(path):
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    m=load('ext_metrics')
    u=pd.read_csv(path,encoding='latin1',keep_default_na=False,skipinitialspace=True,usecols=[0,1,5],low_memory=False)
    u=u[u.FSG!='FSG'].copy();u['FSG']=pd.to_numeric(u.FSG)
    cues={w:i for i,w in enumerate(sorted(u.CUE.unique()))}
    q=u[u.TARGET.isin(cues)];idx=np.array([cues[x]for x in m['words']]);n=len(cues)
    f=sp.csr_matrix((q.FSG.to_numpy(),(q.CUE.map(cues),q.TARGET.map(cues))),shape=(n,n))
    assert np.allclose(f[idx,:][:,idx].toarray(),load('ext_directed')['F'])
    g=f+f.T
    val,ev=eigsh(g+g@g,k=400,which='LM',v0=np.random.default_rng(6126).normal(size=n),tol=1e-9)
    v=ev[idx]*abs(val);v/=np.linalg.norm(v,axis=1,keepdims=True)
    a=v@v.T;ref=m['assoc']
    print(n,len(idx),np.max(abs(ref-a)))
    for rule in [lambda x:x>.70,lambda x:x<.14,lambda x:x<.4]:
        print('threshold mismatches',(rule(a)!=rule(ref)).sum())
        assert np.array_equal(rule(a),rule(ref))
def alt():
    mat=load('author_was')['similarity']
    rows=[]
    for task in ['immediate','paz1','paz2','delayed','random']:
        q=[];ns=[]
        for cell in split(task):
            d=load_task(cell)
            result,n=metrics(mat,d['rank'],d['X'],d['person'],'std',0,False)
            q.append(result);ns.append(n)
        counts={k:sum(z[k]for z in ns)for k in ns[0]}
        rows.extend(describe(merge_items(q),dict(task=task,unit='mean',mode='Mundorf_WAS',offset=0,**counts)))
    df=pd.DataFrame(rows);df.to_csv(R/'matrix_sensitivity.csv',index=False)
    print(df[(df.endpoint=='B')&df['compare'].isin(['AB-W','BC-W'])][['task','compare','est','lo','hi']].round(4).to_string(index=False))
if __name__=='__main__':
    import sys
    alt()
    if len(sys.argv)>1:rebuild(Path(sys.argv[1]))
