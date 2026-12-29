"""Reproduce locked study-2 interruption pooling and address initial practice.
Original analysis removed the first TWO per session. The introductory 14-list session has FOUR such lists.
For correction, take the final ten of every session; show a separate check dropping the entire intro session.
"""
import word_delay as dlg
from word_pair import *
def balanced(which='balanced'):
 d=quick('ext2')
 mask=(d['session']!=7)|(d['L']>4)
 if which=='omit_intro':mask=d['session']>7
 v={k:q[mask]for k,q in d.items()}
 frame=pd.DataFrame({k:v[k]for k in ['person','session','L','end','pre']})
 cells=frame.groupby(['person','session','pre','end']).size().unstack([2,3])
 assert (cells==2).all().all()and len(cells)*10==len(frame)
 return v
def corrected(tag):
 d=balanced(tag)
 target=C/('timing_'+tag);target.mkdir(exist_ok=True)
 res=R/('timing_'+tag);res.mkdir(exist_ok=True)
 q,t=null(d)
 np.savez(target/'quota_ext2.npz',p=q,q=t)
 dlg.quick=lambda _:d;dlg.C=target;dlg.R=res
 print(tag,len(d['person']),sum(d['end']>0),len(set(d['person'])))
 dlg.conditions()
def prior_codes():
 q=pd.read_pickle(C/'ext_layout.pkl').sort_values(['person','session','L']).reset_index(drop=True);table=q[q.num.eq(q.groupby(['person','session']).L.transform('size'))]
 ids=[]
 # Participants with all 3 training visits and any test visit. Recover this mapping before fitting.
 e=quick('ext1');visits=[np.unique(e['session'][e['person']==u])for u in np.unique(e['person'])]
 who=np.asarray([i for i,s in enumerate(visits)if (s<3).sum()==3 and (s>=3).any()])
 if (C/'short_TS.npz').is_file():assert np.array_equal(who,np.load(C/'short_TS.npz')['which'])
 for j in (1,2):
    x=table[(table.exp==j)&((j==1)|(table.L>2))]
    aa=pd.factorize(x.person)[0];ids.append(np.unique(x.person))
    observed=quick(f'ext{j}')
    assert np.array_equal(aa,observed['person'])
    seq=norms(True)[0]
    assert np.array_equal(np.array([[seq[word]for word in row]for row in x.words]),observed['X'])
 report={v:j for j,v in enumerate(ids[0][who])}
 return np.array([report.get(v,-1)for v in ids[1]])
if __name__=='__main__':
 for label in ['balanced','omit_intro']:corrected(label)
 print('with eligible first task models',sum(prior_codes()>=0))
