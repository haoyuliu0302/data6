"""Exact counterexamples to an interpretation of the joint role contrast as unique process identification."""
from fractions import Fraction as F
from new_data import R
import json
def tilt(s,k,q):
    u=list(s);u[k]*=q
    return [p/sum(u)for p in u]
def witness(label,p,s,t,r1,r2):
    def mixture(k,x,y):
        return [p*v+(1-p)*u for v,u in zip(tilt(s,k,x),tilt(t,k,y))]
    w=mixture(0,1,1)
    ab=mixture(0,*r1)
    bc=mixture(1,*r2)
    assert all(sum(u)==1 for u in (w,ab,bc))
    D=w[1]-ab[1];E=w[0]-bc[0]
    assert D>0 and bc[1]>w[1]
    return dict(label=label,w=w,ab=ab,bc=bc,D=D,E=E,ratio=(E/D),rAB=r1,rBC=r2)
def calculate():
    # Two purely early-word gains give role tracking with ZERO reverse cost if gain depends on location.
    x=witness('side_specific',F(1,5),[F(3,10),F(7,10),0,0],[0,F(1,10),F(8,10),F(1,10)],(3,1),(1,4))
    assert x['D']==F(21,400) and x['E']==0
    # A large common gain on rare AB contests can make the reverse cost small even with side-independent gains.
    y=witness('high_gain',F(1,5),[F(1,50),F(49,50),0,0],[0,F(1,10),F(8,10),F(1,10)],(30,3),(30,3))
    assert y['ratio']<F(6,100)
    (R/'mixture_witness.json').write_text(json.dumps([x,y],default=float,indent=1),encoding='utf8')
    print('exact role checks passed',float(x['E']),float(y['ratio']))
if __name__=='__main__':calculate()
