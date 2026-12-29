"""Contrasts matched on design exposures. Fixed weights, no demeaning on sparse matched cells for person inference."""
import numpy as np
from scipy.stats import t
from b1_entry import point,cluster
def robust(y,z,res,eff,person,lexical,pair):
    # WLS contrast using harmonic strata weights. The exposure design and support are held fixed.
    # res is z minus its stratum-specific mean, eff = sum res**2 = sum positive res.
    z=np.asarray(z,dtype=bool);p1=(res[z]@y[z])/eff;p0=-(res[~z]@y[~z])/eff
    beta=p1-p0
    psi=(y-np.where(z,p1,p0))*res/eff
    assert abs(psi.sum())<1e-8
    a=point(beta,cluster(psi,person))
    b=point(beta,cluster(psi,lexical))
    c=point(beta,cluster(psi,pair))
    ix=np.unique(np.column_stack([person,lexical]),axis=0,return_inverse=True)[1]
    d=point(beta,cluster(psi,ix))
    df=min(a['clusters'],b['clusters'])-1
    critical=t.ppf(.975,df)
    # Additive envelope shown separately to display sensitivity to the subtraction in two-way inference.
    var=a['se']**2+b['se']**2
    r=critical*np.sqrt(max(0.,var-d['se']**2))
    rplus=critical*np.sqrt(var)
    if a['se']<1e-12:
        a.update(lo=np.nan,hi=np.nan,p=np.nan,status='zero estimated sampling variance; uninformative')
        b['lo']=b['hi']=c['lo']=c['hi']=r=rplus=np.nan
    return dict(**a,hi_rate=p1,lo_rate=p0,identity_clusters=b['clusters'],lex_lo=b['lo'],lex_hi=b['hi'],pair_lo=c['lo'],pair_hi=c['hi'],
        cross_lo=beta-r,cross_hi=beta+r,add_lo=beta-rplus,add_hi=beta+rplus)
