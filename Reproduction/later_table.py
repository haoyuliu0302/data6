"""Optional descriptive table for the three immediate free recall experiments.
Place this script under Reproduction/ and run python -B later_table.py, or pass the path
to Reproduction/ as the first argument. Only the terminal position comparison is used.
"""
from pathlib import Path
import sys
import numpy as np,pandas as pd,scipy.stats as stats
b6=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
def rnd(x):return np.asarray(x).round(10).tolist()
out={}
p=b6/'inputs'
if not (p/'ext_metrics.npz').exists() and (p/'ext_metrics.npz.part1').exists():
    (p/'ext_metrics.npz').write_bytes((p/'ext_metrics.npz.part1').read_bytes()+(p/'ext_metrics.npz.part2').read_bytes())
mat=np.load(p/'ext_metrics.npz',allow_pickle=False)['assoc']
pz=np.load(p/'paz_scored.npz',allow_pickle=False)
ps=np.load(p/'trials_ext1.npz',allow_pickle=False)
out['6']={}
for ex in (0,1,2):
 results=[]; ph=[]; hh=[]; later=[]
 if ex:cells=[(n,v) for n in (12,24) for v in (0,1)]
 else:cells=[(16,None)]
 for length,v in cells:
  if ex:
   chose=(pz['exp']==ex)&(pz['length']==length)&(pz['audio']==v)
   x=pz['X'][chose,:length];q=pz['rank'][chose,:length];u=pz['person'][chose]
  else:x,q,u=ps['X'],ps['rank'],ps['person']
  assert x.min()>=0
  a,b,c=x[:,-3:].T
  l,r,side=mat[a,b],mat[b,c],mat[c,a]
  m=np.array([(l>.7)&(r<.14)&(side<.14),(l<.14)&(r<.14)&(side<.14),(r>.7)&(l<.14)&(side<.14)])
  v1=(q[:,-2]==1);v2=(q[:,-2]>0)
  counts=m.sum(axis=1)
  mean1=(m*v1).sum(axis=1)/counts; mean2=(m*v2).sum(axis=1)/counts
  results.append([counts,mean1,mean2])
  eff=(v1-mean1[:,None])*m/counts[:,None]
  # First recorded output is rank one. An intrusion occupies a slot.
  # Use all included lists, including empty recalls. No conditioning on a hit.
  later_b=(q[:,-2]>1)
  assert np.all(v1.astype(int)+later_b.astype(int)==v2)
  lp=(m*later_b).sum(axis=1)/counts
  assert np.allclose(lp,mean2-mean1)
  later.append(lp)
  ll=(later_b-lp[:,None])*m/counts[:,None]
  hh.append(pd.DataFrame({'person':u,'ab':ll[0],'w':ll[1],'bc':ll[2]}))
  ph.append(pd.DataFrame({'person':u,'ab':eff[0],'w':eff[1],'bc':eff[2]}))
 ct=np.sum(np.array(results)[:,0,:],0).astype(int)
 F,E=np.mean(np.array(results)[:,1:,:],0)
 infl=pd.concat(ph).groupby('person').sum()/len(cells)
 G=len(infl);diff=infl.bc-infl.ab
 ci=(F[2]-F[0])+np.array([-1,1])*np.sqrt((diff**2).sum()*G/(G-1))*stats.t.ppf(.975,G-1)
 sim=[]
 for comp,j in [('ab',0),('bc',2)]:
  dx=infl[comp]-infl.w
  sim.append(rnd(((F[j]-F[1])+np.array([-1,1])*np.sqrt((dx**2).sum()*G/(G-1))*stats.t.ppf(1-.05/12,G-1))*100))
 out['6'][str(ex)]=dict(counts=ct.tolist(),people=G,start=rnd(100*F),ever=rnd(100*E),BC_AB=rnd(100*np.r_[F[2]-F[0],ci]),simul=sim)
 laterp=np.mean(later,axis=0)
 aggregate=pd.concat(hh).groupby('person').sum()/len(cells)
 assert np.array_equal(aggregate.index,infl.index)
 checks={}
 for name,target,ref in [('AB-W',0,1),('BC-W',2,1),('BC-AB',2,0)]:
  hmat=aggregate[['ab','w','bc']].to_numpy()
  infl_diff=hmat[:,target]-hmat[:,ref]
  half=stats.t.ppf(.975,G-1)*np.sqrt((infl_diff**2).sum()*G/(G-1))
  delta=laterp[target]-laterp[ref]
  checks[name]=rnd(100*np.array([delta,delta-half,delta+half]))
 out['6'][str(ex)]['later']=rnd(100*laterp)
 out['6'][str(ex)]['later_contrasts']=checks
 assert ct.sum()==[13860,12009,19868][ex] and G==[195,888,1469][ex]
 assert np.allclose(F*100,[[10.1,16.4,32.4],[7.5,14.3,30.3],[7.8,12.8,27.1]][ex],atol=.05001)
 assert np.allclose(ci*100,[[19.5,25.2],[17.5,28.0],[15.4,23.2]][ex],atol=.051)
 assert sim[0][1]<0<sim[1][0]

cols=[]
for j,lab in enumerate(['PEERS 1','Online 1','Online 2']):
 d=out['6'][str(j)]
 for k,i,h in [('AB-W',0,1),('BC-W',2,1),('BC-AB',2,0)]:
  pts,lo,hi=d['later_contrasts'][k]
  vals=(d['start'][i]-d['start'][h],pts,lo,hi,d['ever'][i]-d['ever'][h])
  assert abs(vals[0]+vals[1]-vals[-1])<.00004
  cols.append((lab,k,*vals))
print(pd.DataFrame(cols,columns=['study','comparison','first_pp','later_pp','later_lo','later_hi','ever_pp']).to_csv(index=False,float_format="%.5f",lineterminator="\n"),end="")

