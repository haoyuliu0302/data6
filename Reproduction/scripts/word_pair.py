"""Paired outcomes. No repetition counted twice. Analyses use event logs, never EEG samples."""
from word_data import *
from word_quota import null
from scipy.stats import t as tdist
from functools import cached_property
import time
def generate(phase):
 data=quick(phase)
 p,q=null(data)
 np.savez(C/('quota_'+phase+'.npz'),p=p,q=q)
def center(y,factors,eps=3.e-10):
 z=np.asarray(y,dtype='float64').copy()
 for it in range(350):
    change=0.
    for code,size in factors:
        m=np.bincount(code,weights=z)/size
        z-=m[code];change=max(change,np.max(np.abs(m)))
    if change<eps:return z
 raise ArithmeticError('Absorption error '+str(change))
def coef_record(beta,se,n):
 half=se*tdist.ppf(.975,n-1)
 return dict(est=beta,se=se,lo=beta-half,hi=beta+half,p=2*tdist.sf(abs(beta)/se,n-1)if se>0 else np.nan)
def secluster(x,g):
 sums=np.bincount(g,weights=x)
 n=np.count_nonzero(np.bincount(g))
 if n<=1:return np.nan
 return np.sqrt((sums@sums)*n/(n-1.))
def describe(g):
 return [(u,np.maximum(1,np.bincount(u)))for u in g]
def estimate(y,z,w,people,pairs,groups,bounds=True):
 val=np.dot(z,y)
 if not bounds:return dict(est=val)
 res=center(y,groups)
 # w is the residualized adjacency interaction. z is the FWL weight.
 residual=res-w*val;score=z*residual;nc=np.count_nonzero(np.bincount(people))
 se=secluster(score,people);sep=secluster(score,pairs)
 return dict(**coef_record(val,se,nc),se_pair=sep)
def logratio(person,y11,y10,y01,y00):
 cells=[];g=[]
 for v in (y11,y10,y01,y00):
    scores=np.bincount(person,weights=v)
    cells.append(scores.sum());g.append(scores)
 vals=np.array(cells)
 if vals.min()<=0:return np.nan,np.zeros(len(g[0]))
 coeff=np.array([1.,-1.,-1.,1.])
 theta=coeff@np.log(vals);psi=coeff@(np.array(g)/vals[:,None])
 return theta,psi
def makepairs(data,m,high,low=.14,lag=6,exclude_flank=False,interior=False,strict=False,external=False):
 x=data['X'];n,L=x.shape;G=len(m)
 ii,jj=np.triu_indices(L,k=1)
 use=((jj-ii==1)|(jj-ii>=lag))
 if interior:use&=(ii>=2)&(jj<L-2)
 ii=ii[use];jj=jj[use]
 val=m[x[:,ii],x[:,jj]]
 keep=(val>high)|(val<low)
 if strict:keep&=data['goodclock'][:,None]
 rowh,colh=np.nonzero(keep)
 del val,keep
 row=rowh.astype(np.int32);i=ii[colh].astype(np.int16);j=jj[colh].astype(np.int16)
 del rowh,colh
 if exclude_flank:
    _,ar,_,_=norms(external)
    ok=np.ones(len(row),dtype=bool)
    for a,b in [(i,j),(j,i)]:
        for side in (-1,1):
            nbr=a+side;valid=(nbr>=0)&(nbr<L)&(nbr!=b)
            ok &= (~valid)|(ar[x[row,a],x[row,np.clip(nbr,0,L-1)]]<.4)
    row,i,j=[r[ok]for r in (row,i,j)]
 a=x[row,i];b=x[row,j];pair=np.minimum(a,b)*G+np.maximum(a,b)
 adj=(j-i==1)
 both=(np.bincount(pair[adj],minlength=G*G)>0)&(np.bincount(pair[~adj],minlength=G*G)>0)
 ok=both[pair]
 return row[ok],i[ok],j[ok],pair[ok],m[a[ok],b[ok]]>high
def cell_effects(rowslot,A,B,target,person,tab,phase,version):
 # person influence using actual ratios; integer states and expected counts are kept apart
 cells=[];diffs=[]
 for scope,z in [('raw',target[0]),('quota',target[1])]:
    for k in range(4):
        sel=rowslot==k;aa=A[sel]if scope=='raw'else target[2][sel];bb=B[sel]if scope=='raw'else target[3][sel]
        yy=z[sel];oo=aa+bb-yy;mean=(aa+bb)/2
        # marker slots and participant numbers both preserved
        th,psi=logratio(person[sel],yy,aa-yy,bb-yy,1-oo)
        n=sel.sum();g=np.bincount(person[sel],minlength=person.max()+1)
        high=int(k>1);adj=int(k%2==1)
        cells.append(dict(phase=phase,version=version,scope=scope,high=high,adj=adj,n=n,M=mean.mean(),both=yy.mean(),any=oo.mean(),neither=1-oo.mean(),theta=th))
        for key,u in [('M',mean),('any',oo),('both',yy),('theta',None)]:
            if u is None:
                score=np.zeros(len(g));score[:len(psi)]=psi;v=th
            else:
                v=u.mean();score=(np.bincount(person[sel],weights=u,minlength=len(g))-v*g)/n
            tab[scope,k,key]=(v,score)
 for key in ('M','any','both','theta'):
    for typ,mask in [('low',[-1,1,0,0]),('high',[0,0,-1,1]),('interaction',[1,-1,-1,1])]:
        for scope,formula in [('raw',{'raw':1}),('quota',{'quota':1}),('over_quota',{'raw':1,'quota':-1})]:
            val=0.;score=np.zeros(person.max()+1)
            for cat,w in formula.items():
                for k,a in enumerate(mask):
                    v,s=tab[cat,k,key];val+=w*a*v;score+=w*a*s
            num=len(score);se=np.sqrt(score@score*(num/(num-1)))
            diffs.append(dict(phase=phase,version=version,scope=scope,metric=key,contrast=typ,**coef_record(val,se,num)))
 return cells,diffs
def analyze(phase,version='main',full=True):
 start=time.monotonic();d=quick(phase);ext=phase.startswith('ext');ids,A,G,U=norms(ext)
 L=d['X'].shape[1]
 q0=C/('quota_'+phase+'.npz')
 if not q0.exists():generate(phase)
 f=np.load(q0);p=f['p'];q=f['q']
 scale,hi,lo={'glove':(G,.50,.15),'direct':(U,.0999999,.00001)}.get(version,(A,.70,.14))
 args=dict(external=ext,exclude_flank=version=='isolate',interior=version=='interior',strict=version=='timed',lag=3 if version=='gap3'else 6)
 row,i,j,pair,strong=makepairs(d,scale,hi,lo,**args)
 people=d['person'][row];adj=j-i==1
 group=strong.astype('int8')*2+adj
 a=d['rank'][row,i];b=d['rank'][row,j]
 ra=(a>0).astype(float);rb=(b>0).astype(float)
 qa=p[row,i];qb=p[row,j];qboth=q[row,i,j];del q,p
 both=ra*rb;mean=(ra+rb)/2
 cells,diffs=cell_effects(group,ra,rb,(both,qboth,qa,qb),people,{},phase,version)
 suffix=phase+'_'+version
 pd.DataFrame(cells).to_csv(R/('cells_'+suffix+'.csv'),index=False)
 pd.DataFrame(diffs).to_csv(R/('logOR_'+suffix+'.csv'),index=False)
 pos=(i*L+j).astype('int32')
 # One common adjacency contrast with exact unordered pair, list, and joint ordinal-position effects.
 ids0=describe([pair,row,pos])
 raw=(strong&adj).astype(float)
 w=center(raw,ids0);z=w/(w@raw)
 assert abs(z@raw-1)<1e-6 and all(np.max(abs(np.bincount(k,weights=z)))<1e-7 for k,v in ids0)
 print(suffix,'observations',len(z),'high',np.bincount(group),'weights',[round(z[group==k].sum(),4)for k in range(4)],flush=True)
 def vec(key):
    if key=='M':return mean
    if key=='both':return both
    if key=='any':return 2*mean-both
    if key=='coupling':return (ra-qa)*(rb-qb)-(qboth-qa*qb)
    if key=='both_net':return both-qboth
    if key=='any_net':return 2*mean-both-qa-qb+qboth
    if key=='M_net':return mean-(qa+qb)*.5
    if key=='joined':return both*(abs(a-b)==1)
    if key=='apart':return both*(abs(a-b)>1)
    if key=='first':return ((a==1)|(b==1)).astype(float)
    if key=='one':return (ra!=rb).astype(float)
    raise KeyError(key)
 main=['M','both','any','coupling','both_net','any_net','M_net','joined','apart','first','one']
 result=[]
 for key in main:
    scores=estimate(vec(key),z,w,people,pair,ids0,bounds=full or key in ('coupling','any','M','both'))
    result.append(dict(phase=phase,version=version,metric=key,n=len(z),high=int(strong.sum()),groups=len(np.unique(people)),**scores))
 a0=pd.DataFrame(result);a0.to_csv(R/('interaction_'+suffix+'.csv'),index=False)
 print(a0[['metric','est','se','p','se_pair']].round(6).to_string(index=False),flush=True)
 print('elapsed',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
 if len(sys.argv)<2:raise SystemExit("Choose a released phase")
 for v in sys.argv[2:]or ['main']:analyze(sys.argv[1],v,v=='main')
