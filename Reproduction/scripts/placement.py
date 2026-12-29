"""Exploratory tests of position and competition. Uses exact ordered identities without selecting outputs."""
from front_paths import *
from overlap_uncertainty import robust
def split(program):
    return [f'{program}{ch}{n}'for ch in 'va'for n in [12,24]]if program.startswith('paz')else[program]
def layouts(program):
    A=load('ext_metrics')['assoc'];rec=[]
    for tag in split(program):
        d=load_task(tag);x=d['X'];p=d['person'];z=d['rank']
        last=x[:,-1].astype('int64')
        samples=A[last[:,None],x[:,:-1]]
        unique=(samples>.7).sum(1)==1
        r,k=np.nonzero((samples>.7)&unique[:,None])
        gap=x.shape[1]-1-k
        F=last[r];N=x[r,k].astype('int64')
        pair=N*1638+F
        e=z[r,-2];l=z[r,-1];n=z[r,k]
        rec.append(pd.DataFrame(dict(tag=tag,p=p[r],pair=pair,word=F,length=x.shape[1],gap=gap,
            pen_weak=samples[r,-1]<.14,pen=e==1,last=l==1,either=(e==1)|(l==1),last_hit=l>0,
            seq=(e==1)&(l==2),assoc=n==1,assoc_seq=(n==1)&(l==2),start=z[r,0]==1)))
    return pd.concat(rec,ignore_index=True)
def within(frame,program,by,scope,secondary):
    q=frame
    if scope=='lag3':q=q[q.gap!=2]
    if scope=='weak_pen':q=q[(q.gap==1)|q.pen_weak]
    x=(q.gap==1).to_numpy(dtype=float)
    i=q.groupby(by,sort=True).ngroup().to_numpy();n=np.bincount(i);m=np.bincount(i,weights=x)
    ok=(m[i]>0)&(n[i]>m[i])
    tx=x[ok];a=q[ok];v=a.p.to_numpy()
    support=dict(task=program,scope=scope,match=secondary,ordered_pairs=a.pair.nunique(),people=a.p.nunique(),
        n_adj=int(tx.sum()),n_sep=int(len(tx)-tx.sum()),cells=np.unique(i[ok]).size,adj_total=int(x.sum()),sep_total=int(len(x)-x.sum()))
    if min(a.pair.nunique(),a.p.nunique())<2 or min(support['n_adj'],support['n_sep'])<3:
        return support,[]
    i=i[ok];n=n[i];m=m[i]
    res=tx-m/n;eff=res@res
    assert eff>0 and abs(res.sum())<1e-6
    support.update(overlap=eff)
    outs=[]
    for key in ['pen','last','either','seq','last_hit','assoc','assoc_seq','start']:
        y=a[key].to_numpy(dtype=float)
        dy=y-np.bincount(i,weights=y)[i]/n
        beta=res@dy/eff
        interval=robust(y,tx,res,eff,v,a.word.to_numpy(),a.pair.to_numpy())
        assert abs(interval['est']-beta)<1e-8
        outs.append(dict(**support,metric=key,adj=interval['hi_rate'],sep=interval['lo_rate'],**interval))
    return support,outs
def fixed():
    out=[];supp=[]
    for program in ['immediate','delayed','paz1','paz2','random']:
        d=layouts(program)
        reg=[(['pair','length'],'primary'),(['pair','p','length'],'person')]
        if program.startswith('paz'):reg.extend([(['pair','tag'],'cell'),(['pair'],'pooled')])
        for group,lab in reg:
            for level in ['all','lag3','weak_pen']:
                a,b=within(d,program,group,level,lab);out.extend(b);supp.append(a)
    pd.DataFrame(supp).to_csv(R/'placement_support.csv',index=False)
    df=pd.DataFrame(out)
    df.to_csv(R/'placement.csv',index=False)
    print(df[(df.scope=='all')&(df.match=='primary')&df.metric.isin(['last','seq','either','last_hit'])][['task','ordered_pairs','people','n_adj','n_sep','metric','adj','sep','est','lo','hi','pair_lo','pair_hi']].round(4).to_string(index=False))
def inner(d,A):
    x=d['X'];p=d['person'];z=d['rank']
    out={}
    def put(lab,v,psi,ok):
        out[lab]=(v,pd.Series(psi[ok]).groupby(p[ok]).sum())
    a,b,c=x[:,-3:].T
    h0,h1,h2=A[a,b],A[a,c],A[b,c]
    weak=(h0<.14)&(h1<.14)&(h2<.14);front=(h0>.70)&(h1<.14)&(h2<.14);back=(h0<.14)&(h1<.14)&(h2>.70)
    g=h2>.70;w=h2<.14
    ns=dict(weak=int(weak.sum()),front=int(front.sum()),back=int(back.sum()),strong=int(g.sum()),low=int(w.sum()))
    masks=[('any',g,w),('front',front,weak),('back',back,weak),('shift',back,front)]
    for name,m,n in masks:
        if min(m.sum(),n.sum())<3:continue
        j,k,l=(z[:,-3:]==1).T
        for key,y in dict(start1=z[:,0]==1,pre=j,pen=k,last=l,last_two=k|l,three=j|k|l,
                           forward_pen=k&(z[:,-1]==2),forward_pre=j&(z[:,-2]==2)).items():
            v=y[m].mean();u=y[n].mean()
            put(name+'_'+key,v-u,m*(y-v)/m.sum()-n*(y-u)/n.sum(),m|n)
        if name!='any':continue
        other=~(k|l)
        for key,y,b0 in [('log_pen_other',k,other),('log_last_other',l,other),('log_pen_last',k,l),('log_either_other',k|l,other)]:
            counts=[(f&q).sum() for f,q in [(m,y),(m,b0),(n,y),(n,b0)]]
            if min(counts)<1:continue
            s,u,h,w0=counts
            logratio=np.log(s*w0/(h*u))
            inf=m*(y/s-b0/u)-n*(y/h-b0/w0)
            put(key,logratio,inf,m|n)
    return out,ns
def side():
    A=load('ext_metrics')['assoc']
    rows=[]
    for program in ['immediate','delayed','paz1','paz2','random']:
        hits={};counts={}
        for name in split(program):
            hits[name],counts[name]=inner(load_task(name),A)
        def add(group,name):
            take=[v for v in group]
            agg=merge_items([hits[k]for k in take])
            n={key:sum(counts[k][key]for k in take)for key in counts[take[0]]}
            for key,(v,s) in agg.items():
                rows.append(dict(task=program,unit=name,metric=key,**n,**point(v,s.to_numpy())))
            return agg
        add(list(hits),'average')
        if len(hits)>1:
            for key in hits:add([key],key)
            st=add([k for k in hits if k.endswith('12')],'short')
            ln=add([k for k in hits if k.endswith('24')],'long')
            for key in sorted(set(st)&set(ln)):
                v=st[key][0]-ln[key][0]
                psi=st[key][1].sub(ln[key][1],fill_value=0)
                rows.append(dict(task=program,unit='short_minus_long',metric=key,**point(v,psi.to_numpy())))
    df=pd.DataFrame(rows);df.to_csv(R/'alternatives.csv',index=False)
    print(df[df.unit.eq('average')&df.metric.str.startswith('log')][['task','metric','est','lo','hi']].round(3).to_string(index=False))
if __name__=='__main__':fixed();side()
