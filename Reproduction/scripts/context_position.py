"""Exact position standardization and terminal accounting on the same actual 12-item schedules."""
from context_compare import *
def extra(y,cell):
    row,i,h,w,pair=cell
    a=np.where(y>0,y,9999);b=a[row,i];c=a[row,i+1];first=np.minimum(b,c)
    reach=first<9999;earlier=b<c
    terminal=reach&(first==y.max(1)[row])
    initial=first==1
    active=reach&(first>1)&(y[row]==first[:,None]-1).any(1)
    after_break=reach&~(initial|active)
    assert np.array_equal(active,variables(y,cell)[2].astype(bool))
    assert np.array_equal(reach,initial.astype(int)+active+after_break)
    return np.array([reach,earlier,initial,initial&earlier,active,active&earlier,terminal,terminal&earlier,
                active&terminal,after_break&terminal,initial&terminal],dtype=np.uint8)
def summary(a,z,cell,p,mode,variant):
    row,i,h,w,lex=cell
    pp=p[row]
    stats=[];out=[]
    for label,den,num in [('reach',None,0),('earlier',0,1),('earlier_initial',2,3),
                 ('earlier_ongoing',4,5),('terminal',0,6),('earlier_terminal',6,7)]:
        ok=[]
        for pos in range(11):
            q=(i==pos);u={};ns=[]
            for group,high in [('hi',h),('lo',~h)]:
                take=q&high
                ns.append(float(w[take].sum()))
                for side,v in [('obs',a),('sim',z)]:
                    d=v[den]if den is not None else np.ones(len(row))
                    nm=w[take]@v[num,take];div=w[take]@d[take]
                    est=nm/div if div>0 else np.nan
                    u[side,group]=(est,div)
            info=dict(config=variant,similarity=mode,outcome=label,start_position=pos+1,hi_w=ns[0],lo_w=ns[1])
            for (side,s),(m,n)in u.items():info[side+'_'+s]=m;info[side+'_'+s+'_denom']=n
            info['estimable']=all(n>0 for m,n in u.values())
            out.append(info)
            if info['estimable']:ok.append(pos)
        if not ok:continue
        for equal in [True,False]:
            # weights for the second option depend on the design, not on the agent or chance of contact
            design=np.bincount(i,weights=w,minlength=11)[ok]
            weight=np.ones(len(ok))/len(ok)if equal else design/design.sum()
            wk=np.zeros(11);wk[ok]=weight
            score=np.zeros(len(i));val={}
            for side,v,sgn in [('human',a,1.),('model',z,-1.)]:
                target=0.
                for use,s in [(h,1.),(~h,-1.)]:
                    d=v[den]if den is not None else np.ones(len(row));y=v[num]
                    m=np.bincount(i,weights=w*use*y,minlength=11);n=np.bincount(i,weights=w*use*d,minlength=11)
                    u=m/np.where(n>0,n,1)
                    target+=s*(wk@u)
                    score+=sgn*s*wk[i]*w*use*(y-u[i]*d)/np.where(n[i]>0,n[i],1)
                val[side]=target
            assert abs(score.sum())<1e-7
            diff=val['human']-val['model']
            l=point(diff,cluster(score,lex))
            stats.append(dict(config=variant,similarity=mode,outcome=label,average='equal'if equal else'by_exposure',
                positions=' '.join(str(k+1)for k in ok),count=len(ok),**val,**point(diff,cluster(score,pp)),
                lex_lo=l['lo'],lex_hi=l['hi']))
    return out,stats
def run():
    x,X,y,pid=matched();A=np.load(C/'ext_metrics.npz')['assoc'];W=np.load(C/'extension_vectors.npz')['W']
    out=[];tabs=[];counts=[]
    for key in CONFIG:
        for mode,mat in ([('USF',A),('word2vec',W)]if key=='printed'else[('USF',A)]):
            cell=cells(X,mat,pid,x['audio'],mode,'full',True)
            obs=extra(y,cell);sim=np.mean([extra(v,cell) for v in paths(x,key)],axis=0,dtype=float)
            a,b=summary(obs,sim,cell,pid,mode,key);out+=a;tabs+=b
            r,i,h,w,lex=cell
            for side,z in [('human',obs),('model_per_rep',sim)]:
                for label,ok in [('strong',h),('weak',~h)]:
                    assert abs(z[6,ok].sum()-z[8:,ok].sum())<1e-7
                    for typ,v in [('unweighted_on_overlap',np.ones(len(w))),('order_balanced',w)]:
                        measures={k:v[ok]@z[j,ok] for j,k in enumerate(['reach','earlier','first','first_early','ongoing','ongoing_early','terminal','terminal_early','term_ongoing','term_broken','term_first'])}
                        counts.append(dict(config=key,similarity=mode,agent=side,group=label,weighting=typ,
                            exposures=v[ok].sum(),continuations=measures['reach']-measures['terminal'],**measures))
    df=pd.DataFrame(tabs)
    df.to_csv(R/'context_adjusted.csv',index=False)
    pd.DataFrame(out).to_csv(R/'context_by_position.csv',index=False)
    pd.DataFrame(counts).to_csv(R/'context_terminal.csv',index=False)
    print(df[(df.config=='printed')&df.average.eq('equal')][['similarity','outcome','count','human','model','est','lo','hi']].round(5).to_string(index=False))
if __name__=='__main__':run()
