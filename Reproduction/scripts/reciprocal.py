"""Joint constraints on state-mixtures with a common earlier-member gain.
No parameter in the bound is fitted to the AB target outcomes. The choice of diagnostics was exploratory.
"""
from move_predict import *
def bound(beta,D,E,R):
    den=R-(R+1)*D/beta
    u=1/3
    base=(R-(R+1)*u)**2
    tan=(R*D-(R+1)*u*u*beta)/base
    return dict(simple=D/R-E,tangent=tan-E,polynomial=D-E*den,cap_violation=D-beta*(1-1/R),
                observed_beta=beta,observed_D=D,observed_E=E)
def check():
    rng=np.random.default_rng(629118)
    for j in range(60):
        n=8000
        w=rng.dirichlet([.12,.19,.17,.27],size=(n,7))
        a,b=w[:,:,0],w[:,:,1]
        R=rng.uniform(1.65,15,(n,1))
        k=(R-1)*rng.uniform(0,1,a.shape)
        d=k*a*b/(1+k*a);e=k*a*b/(1+k*b)
        q=bound(b.mean(1),d.mean(1),e.mean(1),R[:,0])
        assert all(q[k].max()<1e-10 for k in ['simple','tangent','polynomial','cap_violation'])
    # If a competing option has zero baseline probability on every occasion
    # the reference word can win, boosting another member need have no spillover to that option.
    for a in [.05,.2,.5,.8,.94]:
        for r in [2.,2.56,4.,10.]:
            b=1-a;k=r-1
            d=k*a*b/(1+k*a);e=k*a*b/(1+k*b)
            assert abs(bound(b,d,e,r)['polynomial'])<1e-12
    # A fixed gain 2.5 arbitrarily concentrating on AB-only and C-only races
    # changes B:C in aggregate, and yet only A was multiplied.
    weak=[.15,.25,.6];ab=[.24,.16,.6]
    assert np.allclose(np.array([.15*2.5,.25])/(.15*2.5+.25)*.4,ab[:2])
    print('480000 mixtures with 7 states, 20 equality checks, and one witness verified')
def run(nboot=4000):
    rng=np.random.default_rng(625023)
    def weights(n):
        return np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1./n),size=nboot)))
    A=load('ext_metrics')['assoc']
    pid,h=collect(training(),A,0)
    t=learn((weights(len(pid))@h.reshape(len(pid),-1)).reshape(-1,3,4))
    sets={}
    for study in ['paz1','paz2','random','immediate']:
        stats=[];ws={}
        for key in split(study):
            people,h=collect(load_task(key),A,0)
            portion=key[4] if study=='paz2' else '*'
            if portion not in ws:ws[portion]=(people,weights(len(people)))
            old,w=ws[portion]
            assert np.array_equal(old,people)
            n=(w@h.reshape(len(people),-1)).reshape(-1,3,4)
            assert (n.sum(2)>0).all()
            stats.append(n/n.sum(2,keepdims=True))
        sets[study]=np.mean(stats,axis=0)
    sets['online_equal']=(sets['paz1']+sets['paz2'])/2
    pats={'source_early':np.exp(t[:,2]),'source_within':np.exp(t[:,1])}
    pats.update({str(i):np.full(len(t),float(i)) for i in [2,3,4,6,10]})
    stats=[]
    for label,s in sets.items():
        D=s[:,0,1]-s[:,1,1];E=s[:,0,0]-s[:,2,0]
        beta=s[:,0,1]
        for model,R0 in pats.items():
            if label=='immediate'and 'source' in model:continue
            results=bound(beta,D,E,R0)
            for name,q in results.items():
                a,b=np.percentile(q[1:],[2.5,97.5])
                l,u=np.percentile(q[1:],[.625,99.375])
                stats.append(dict(study=label,restriction=model,factor=R0[0],metric=name,est=q[0],lo=a,hi=b,lo4=l,hi4=u,
                                  draws=nboot,drop_B=D[0],drop_A=E[0],B_base=beta[0]))
    df=pd.DataFrame(stats);df.to_csv(R/'reciprocal.csv',index=False)
    print(df[df.metric.isin(['simple','tangent','polynomial'])&df.restriction.eq('source_early')][['study','metric','factor','drop_B','drop_A','est','lo','hi','lo4']].round(4).to_string(index=False))
if __name__=='__main__':check();run()
