"""Participant-clustered contrasts on the full set of presented adjacent pairs.
Coded assignment 0 temporal, 1 semantic, with a contrast temporal minus semantic.
"""
from b1_entry import *
def scores(xs,out,assoc):
    x=xs;rank=out
    r=np.where(rank>0,rank,9999)
    s=assoc[x[:,:-1],x[:,1:]]
    first=(r[:,:-1]<r[:,1:]);second=(r[:,1:]<r[:,:-1]);reach=first|second
    both=(rank[:,:-1]>0)&(rank[:,1:]>0)
    ranks=np.argsort(np.argsort(r,axis=1),axis=1)
    joint=both&(abs(ranks[:,:-1]-ranks[:,1:])==1)
    orient=first.astype(int)-second.astype(int)
    assert (abs(orient)==reach).all()and(joint<=reach).all()
    results={}
    for group,take in [('strong',s>.7),('weak',s<.14)]:
        d=take.sum(1)
        for k,y in [('net',orient),('any',reach),('consecutive',joint),('both',both),('forward',joint&first),('backward',joint&second)]:
            results[group,k]=((y*take).sum(1),d)
    return results
def contrast(obs,initial,test,which,metric):
    n=len(test);order='test'if which=='test'else 'initial'
    pick=test if which=='test'else initial;other=initial if which=='test'else test
    cells={}
    for g in ('strong','weak'):
        num,den=obs[g,metric]
        for j in (0,1):
            vals=0.;infl=np.zeros(n);N=0
            for k in (0,1):
                s=(pick==j)&(other==k)
                d=den[s].sum();v=num[s].sum()/d
                vals+=.5*v;infl[s]=.5*(num[s]-v*den[s])/d
                N+=d
            cells[g,j]=(vals,infl,N)
    out=[]
    for g in ('strong','weak','selective'):
        weights=[1.,0.]if g=='strong'else [0.,1.]if g=='weak'else[1.,-1.]
        means=[];psi=np.zeros(n)
        for j in (0,1):
            score=0.
            for name,w in zip(('strong','weak'),weights):
                mu,inf,_=cells[name,j]
                score+=w*mu;psi+=w*inf*(1 if j==0 else -1)
            means.append(score)
        out.append(dict(instruction=order,outcome=metric,contrast=g,temporal=means[0],semantic=means[1],
             n_temporal=cells[g,0][2]if g!='selective'else np.nan,
             n_semantic=cells[g,1][2]if g!='selective'else np.nan,**point(means[0]-means[1],psi)))
    return out
def main():
    raw=load('instruction');out=[]
    for src,A in [('same',load('ext_metrics')['assoc']),('author',load('author_was')['similarity'])]:
        for name,mask in [('all',np.ones(len(raw['passed']),bool)),('passed',raw['passed'])]:
            for phase in (1,2):
                obs=scores(raw['X'][mask,phase-1],raw['rank'][mask,phase-1],A)
                for cue in ['test','initial']:
                    for end in ['net','any','consecutive','both','forward','backward']:
                        out.extend(dict(source=src,sample=name,phase=phase,**z)for z in contrast(obs,raw['study'][mask],raw['test'][mask],cue,end))
    f=pd.DataFrame(out);f['p_Holm']=np.nan
    for phase in [1,2]:
        c=f[(f.phase==phase)&(f.source=='same')&(f['sample']=='all')&(f.instruction=='test')&(f.contrast=='selective')&f.outcome.isin(['net','consecutive'])].sort_values('p')
        assert len(c)==2
        f.loc[c.index,'p_Holm']=np.minimum(1.,np.maximum.accumulate(c.p.to_numpy()*[2,1]))
    f.to_csv(R/'instruction_effects.csv',index=False)
    print(f[(f.source=='same')&(f['sample']=='all')&(f.instruction=='test')&(f.outcome.isin(['net','any','consecutive']))][['phase','outcome','contrast','temporal','semantic','est','lo','hi','p_Holm']].round(4).to_string(index=False))
if __name__=='__main__':main()
