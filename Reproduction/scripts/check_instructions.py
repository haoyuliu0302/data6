"""Exploratory paired test-focus differences across the two lists.
The assignment for test focus was disclosed only after study of List 2."""
from b3_instruction import *
def group_directions(raw,sel,A):
    scores0=[scores(raw['X'][sel,l],raw['rank'][sel,l],A)for l in (0,1)]
    initial=raw['study'][sel];test=raw['test'][sel];n=len(test)
    out=[]
    for key in ['net','any','consecutive','forward','backward']:
        for label,mix in [('strong',[1.,0.]),('weak',[0.,1.]),('selective',[1.,-1.])]:
            psi=np.zeros(n);values=[]
            for phase in range(2):
                val=0.
                for typ,w in zip(('strong','weak'),mix):
                    a,b=scores0[phase][typ,key]
                    for j in (0,1):
                        for k in (0,1):
                            take=(initial==k)&(test==j);den=b[take].sum()
                            mu=a[take].sum()/den
                            coeff=w*.5*(1-2*j)
                            val+=coeff*mu
                            psi[take]+=(2*phase-1)*coeff*(a[take]-mu*b[take])/den
                values.append(val)
            out.append(dict(group=label,metric=key,first=values[0],second=values[1],**point(values[1]-values[0],psi)))
    return out
def main():
    raw=load('instruction');out=[]
    for src,A in [('same',load('ext_metrics')['assoc']),('author',load('author_was')['similarity'])]:
        for label,m in [('all',np.ones(len(raw['test']),bool)),('passed',raw['passed'])]:
            out.extend(dict(source=src,sample=label,**r)for r in group_directions(raw,m,A))
    q=pd.DataFrame(out)
    z=pd.read_csv(R/'instruction_effects.csv').query("instruction=='test'").set_index(['source','sample','phase','contrast','outcome'])
    for r in q.itertuples():
        np.testing.assert_allclose([r.first,r.second],[z.loc[(r.source,r.sample,i,r.group,r.metric)].est for i in [1,2]],atol=1e-9)
    q.to_csv(R/'instruction_change.csv',index=False)
    print(q.query('source=="same" and sample=="all" and metric in ["consecutive","net","any"]')[['group','metric','first','second','est','lo','hi']].round(4).to_string(index=False))
if __name__=='__main__':main()
