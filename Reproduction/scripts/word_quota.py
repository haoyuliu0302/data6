"""Fixed-total independent-recall contrast.
Use elementary symmetric polynomials for the exact first/second inclusion chances
when independent Bernoulli draws with unequal odds are conditioned on the list total.
"""
import numpy as np
from scipy.special import logit
def marginal(w,k,skip):
 # A forward polynomial and a reverse pass for all derivatives in a batch.
 n,m=w.shape;idx=np.arange(n)
 f=np.zeros((m+1,n,m+1),dtype=float);f[0,:,0]=1.
 for i in range(m):
    f[i+1]=f[i]
    if i!=skip:f[i+1,:,1:]+=f[i,:,:-1]*w[:,i,None]
 norm=f[m,idx,k]
 assert np.min(norm)>0
 adj=np.zeros((n,m+1));adj[idx,k]=1
 out=np.zeros((n,m))
 for i in range(m-1,-1,-1):
    if i==skip:continue
    out[:,i]=w[:,i]*np.einsum('ij,ij->i',adj[:,1:],f[i,:,:-1])/norm
    adj[:,:-1]+=adj[:,1:]*w[:,i,None]
 return out
def conditional(odds,counts):
 n,m=odds.shape
 p=np.zeros((n,m));q=np.zeros((n,m,m))
 for k in range(0,n,1024):
    sel=slice(k,k+1024);w=odds[sel];K=counts[sel]
    p[sel]=marginal(w,K,-1)
    for i in range(m):
        q[sel,i,:]=p[sel,i,None]*marginal(w,np.maximum(0,K-1),i)
        q[sel,i,i]=p[sel,i]
 return p,q
def verify_quota():
 from itertools import combinations
 rng=np.random.default_rng(6119)
 for m in (4,8,12):
    w=rng.uniform(.1,6,size=(m+1,m));n=np.arange(m+1)
    p,q=conditional(w,n)
    for k in range(m+1):
        patterns=np.array([[float(j in a)for j in range(m)]for a in combinations(range(m),k)])
        prob=np.prod(np.where(patterns==1,w[k],1.),axis=1);prob/=prob.sum()
        np.testing.assert_allclose(p[k],prob@patterns,atol=5e-13,rtol=5e-13)
        np.testing.assert_allclose(q[k],(patterns.T*prob)@patterns,atol=5e-13,rtol=5e-13)
def estimate_odds(data):
 # Remove the entire focal session from all person/item and position statistics.
 x=data['X'];y=(data['rank']>0).astype(float)
 n,L=x.shape;G=data['person'];S=data['session'];R=int(S.max())+1;M=x.max()+1
 sessions,ix=np.unique(G*R+S,return_inverse=True)
 def ag(u,b):return np.bincount(u.ravel(),weights=b.ravel())[u]
 z=np.broadcast_to(ix[:,None],(n,L));wz=z*M+x
 freq=np.bincount(x.ravel());tot=np.bincount(x.ravel(),weights=y.ravel())
 # subtract just this combination in case the word occurred more than once in a session
 by=ag(wz,y);bn=ag(wz,np.ones_like(y))
 typical=(tot[x]-by+2)/(freq[x]-bn+4)
 key=G[:,None]*M+x
 py=ag(key,y)-by;pn=ag(key,np.ones_like(y))-bn
 item=logit((py+6*typical)/(pn+6))
 # Item weighted odds, with multiplicative serial-position adjustment.
 exp=np.ones_like(y)
 yy=np.zeros((len(sessions),L));nn=np.zeros(len(sessions))
 np.add.at(yy,ix,y);np.add.at(nn,ix,1.)
 pop=(y.sum(0)[None,:]-yy[ix]+2)/(n-nn[ix,None]+4)
 posid=G[:,None]*L+np.arange(L)[None,:]
 sy=ag(posid,y)-yy[ix];sn=ag(posid,exp)-nn[ix,None]
 serial=logit((sy+50*pop)/(sn+50))
 v=item+serial
 return np.exp(np.clip(v-v.mean(1,keepdims=True),-8,8))
def null(data):
 y=(data['rank']>0).astype(int);k=y.sum(1)
 odds=estimate_odds(data)
 p,q=conditional(odds,k)
 assert np.max(abs(p.sum(1)-k))<1e-8
 assert np.max(abs(q.sum(2)-k[:,None]*p))<1e-8
 assert np.max(abs(q-q.transpose(0,2,1)))<1e-8
 return p,q
if __name__=='__main__':verify_quota();print("Exhaustive checks passed.")
