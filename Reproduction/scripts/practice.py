"""Exploratory visit changes specified in ORDER_PLAN.md. No response-based person selection."""
from order_test import *
def estimate(e,tag,coverage,outcome,end):
    s=e[e.valid] if outcome=='entry' else e
    g=s.pid.to_numpy()
    h=s.h.to_numpy(dtype=float)
    time=s.session.to_numpy()/end
    y=(s.earlier if outcome=='entry' else s.z).to_numpy(dtype=float)
    position=s.j.to_numpy().astype(int)+(s.prev.to_numpy().astype(int)*32 if outcome=='entry' else 0)
    controls=[g,position,s.session,s.task,s.listnum,s.a,s.b]
    if outcome=='entry':controls.append(s.qslot)
    z=residual_many(np.column_stack([h,h*time,y]),controls)
    x=z[:,:2]
    b=np.linalg.solve(x.T@x,x.T@z[:,2])
    assert np.linalg.cond(x.T@x)<100
    psi=(x@np.linalg.inv(x.T@x))*(z[:,2]-x@b)[:,None]
    for which,w in [('first',[1,0]),('last',[1,1]),('change',[0,1])]:
        stats=point(b@w,cluster(psi@w,g))
        lexical=point(b@w,cluster(psi@w,s.pair))
        yield dict(task=tag,visits=coverage,outcome=outcome,point=which,n=len(s),strong=int(h.sum()),**stats,lex_lo=lexical['lo'],lex_hi=lexical['hi'])
if __name__=='__main__':
    res=[]
    for lab in ['immediate','delayed']:
        d=data(lab)
        end=d['session'].max()
        assert d['session'].min()==0
        common=np.intersect1d(d['person'][d['session']==0],d['person'][d['session']==end])
        assert (end,len(common))==((6,169)if lab=='immediate'else(22,87))
        e=construct(d,lab)
        for coverage in ['endpoints','trend']:
            q=e[np.isin(e.session,[0,end])&np.isin(e.pid,common)] if coverage=='endpoints' else e
            for out in ['net','entry']:
                res.extend(estimate(q,lab,coverage,out,end))
    df=pd.DataFrame(res);df.to_csv(R/'practice.csv',index=False)
    print(df[['task','visits','outcome','point','n','clusters','est','lo','hi']].round(4).to_string(index=False))
