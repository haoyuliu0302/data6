"""A common overlap population for AB, W and BC. Reused weak lists are aggregated before inference."""
from move_design import *
def build(labels,A):
    terms=[]
    for name in split(labels):
        u=load_task(name);x=u['X'];g=groups(x,A);o=outcomes(u['rank'])
        role=np.select([g['AB'],g['BC'],g['W']],['AB','BC','W'],'unused')
        terms.append(pd.DataFrame(dict(cell=name,who=u['person'],word=x[:,-2],mate=np.where(g['AB'],x[:,-3],x[:,-1]),role=role,**o)))
    d=pd.concat(terms,ignore_index=True)
    return d[d.role!='unused'].reset_index(drop=True)
def match(d,lab,key):
    base=['cell']+(['word']if 'word'in key else[])+(['who']if 'person'in key else[])
    keys=base+(['mate']if 'mate'in key else[])
    g=d.groupby(base).ngroup().to_numpy()
    rows=d.role.ne('W').to_numpy()
    b=d[rows];strong_id=b.groupby(keys).ngroup().to_numpy()
    start=np.unique(strong_id,return_index=True)[1]
    ref_id=g[rows][start];assert np.array_equal(g[rows],ref_id[strong_id])
    weak_n=np.bincount(g[~rows],minlength=max(g)+1)
    count=np.array([np.bincount(strong_id,weights=b.role==x)for x in ['AB','BC']]+[weak_n[ref_id]],float)
    elig=count.min(0)>0
    info=dict(task=lab,match=key,cells=int(elig.sum()))
    if not elig.any():return info,[]
    share=np.zeros(len(elig));share[elig]=1./np.sum(1./count[:,elig],axis=0);share/=share.sum()
    wts=np.zeros(len(d))
    wts[rows]=share[strong_id]/np.maximum(1,count[(b.role=='BC').to_numpy().astype(int),strong_id])
    weak_total=np.bincount(ref_id,weights=share,minlength=len(weak_n))
    wts[~rows]=weak_total[g[~rows]]/np.maximum(1,weak_n[g[~rows]])
    use=wts>0
    f=d[use];p=f.who.to_numpy();words=f.word.to_numpy()
    info.update(people=f.who.nunique(),words=f.word.nunique())
    groups0={}
    for lab2 in ['AB','W','BC']:
        z=wts[use]*f.role.eq(lab2).to_numpy()
        assert abs(z.sum()-1)<1e-8
        info[lab2]=int((z>0).sum())
        info[lab2+'_effective']=1/(z@z)
        groups0[lab2]=z
    for lab2 in ['AB','BC']:
        assert np.allclose(np.bincount(g[use],weights=groups0[lab2]-groups0['W']),0.)
    if 'mate'in key:
        j=f.word.to_numpy().astype('int64')*1638+f.mate
        assert np.allclose(np.bincount(j,weights=groups0['AB']-groups0['BC']),0.)
    out=[]
    if min(info['people'],info['words'],info['cells'])<4:return info,out
    for outcome in ['B','A','C','BthenC','AthenB','hitB','hitC']:
        y=f[outcome].to_numpy(dtype=float)
        rates={k:v@y for k,v in groups0.items()}
        sc={k:v*(y-rates[k])for k,v in groups0.items()}
        for name,h,l in CONTRASTS:
            val=rates[h]-rates[l];influence=sc[h]-sc[l]
            a=point(val,cluster(influence,p));b=point(val,cluster(influence,words))
            n=min(a['clusters'],b['clusters'])-1
            width=np.hypot(a['se'],b['se']);rad=t.ppf(.975,n)*width;sim=t.ppf(1-.05/12,n)*width
            if width<1e-12:
                a['lo']=a['hi']=b['lo']=b['hi']=rad=sim=np.nan
            out.append(dict(**info,outcome=outcome,contrast=name,rate_AB=rates['AB'],rate_W=rates['W'],rate_BC=rates['BC'],
                  **a,lex_lo=b['lo'],lex_hi=b['hi'],sum_lo=val-rad,sum_hi=val+rad,six_lo=val-sim,six_hi=val+sim))
    return info,out
def run():
    a=load('ext_metrics')['assoc'];tables=[];support=[]
    for lab in ['immediate','paz1','paz2','delayed','random']:
        d=build(lab,a)
        for k in ['word_mate','word','person','person_word','person_word_mate']:
            s,f=match(d,lab,k);support.append(s);tables.extend(f)
    df=pd.DataFrame(tables)
    df.to_csv(R/'threeway.csv',index=False)
    pd.DataFrame(support).to_csv(R/'threeway_support.csv',index=False)
    print(df[(df.match=='word_mate')&(df.outcome=='B')][['task','cells','people','words','AB','W','BC','rate_AB','rate_W','rate_BC','contrast','est','lo','hi','six_lo','six_hi']].round(3).to_string(index=False))
if __name__=='__main__':run()
