"""Isolated strong links within a three-position window. Left = AB, right = BC, baseline = W."""
from placement import *
CONTRASTS=[('AB-W','AB','W'),('BC-W','BC','W'),('BC-AB','BC','AB')]
def groups(x,assoc,offset=0,mode='std'):
    j=x.shape[1]-3-offset
    a,b,c=x[:,j:j+3].T
    i,k,r=assoc[a,b],assoc[b,c],assoc[a,c]
    lo,hi=.14,.70
    if mode=='word2vec':
        lo,hi=.188,.515
    sel=dict(W=(i<lo)&(k<lo)&(r<lo),AB=(i>hi)&(k<lo)&(r<lo),BC=(k>hi)&(i<lo)&(r<lo))
    if mode=='word2vec':
        sel=dict(W=(i<=lo)&(k<=lo)&(r<=lo),AB=(i>=hi)&(k<=lo)&(r<=lo),BC=(k>=hi)&(i<=lo)&(r<=lo))
    if mode=='isolated':
        rest=np.concatenate((x[:,:j],x[:,j+3:]),axis=1)
        ok=assoc[x[:,j:j+3,None],rest[:,None,:]].max((1,2))<.4
        sel={k:v&ok for k,v in sel.items()}
    assert (np.stack(list(sel.values())).sum(0)<=1).all()
    return sel
def outcomes(r,offset=0,valid=False):
    j=r.shape[1]-3-offset
    a,b,c=r[:,j:j+3].T
    first=np.where(r>0,r,999).min(1) if valid else 1
    A=a==first;B=b==first;C=c==first
    return {'A':A,'B':B,'C':C,'other':~(A|B|C),'AorB':A|B,'BorC':B|C,'triple':A|B|C,
      'AthenB':A&(b==2),'BthenC':B&(c==2),'BthenA':B&(a==2),'CthenB':C&(b==2),'start1':r[:,0]==first,
      'hitA':a>0,'hitB':b>0,'hitC':c>0,'Bsecond':b==2,'Csecond':c==2}
def metrics(A,rank,idx,person,scope,offset,valid):
    info=outcomes(rank,offset,valid)
    if valid:info={k:info[k]for k in ['A','B','C','other','AorB','BorC','triple']}
    g=groups(idx,A,offset,scope)
    rows={};n={k:int(sel.sum())for k,sel in g.items()}
    for k,mask in g.items():
        if not mask.sum():return None,n
        for name,v in info.items():
            m=v[mask].mean()
            rows[k,name]=(m,pd.Series(mask*(v-m)/mask.sum()).groupby(person).sum())
    for lab,h,w in CONTRASTS:
        for name in info:
            a,b=rows[h,name],rows[w,name];rows[lab,name]=(a[0]-b[0],a[1]-b[1])
    return rows,n
def describe(result,meta):
    out=[]
    for (comp,y),(u,q) in result.items():
        v=point(u,q.to_numpy());sim=t.ppf(1-.05/(2*6),v['clusters']-1)*v['se']
        out.append(dict(**meta,compare=comp,endpoint=y,**v,band6_lo=u-sim,band6_hi=u+sim))
    return out
def effects():
    a,_,w=definitions();w=load('extension_vectors')['W']
    rows=[]
    for lab in ['immediate','delayed','paz1','paz2','random']:
        cells={name:load_task(name)for name in split(lab)}
        for mode,off in [('std',0),('std',1),('std',2),('isolated',0),('valid',0),('word2vec',0)]:
            if mode=='word2vec' and lab[:3]!='paz':continue
            mats=[];ns=[]
            for key,d in cells.items():
                t,n=metrics(w if mode=='word2vec' else a,d['rank'],d['X'],d['person'],mode,off,mode=='valid')
                if t is None:continue
                mats.append(t);ns.append(n)
                if len(cells)>1:rows.extend(describe(t,dict(task=lab,unit=key,mode=mode,offset=off,**n)))
            if len(cells)!=len(mats):continue
            n={k:sum(r[k]for r in ns)for k in ns[0]}
            rows.extend(describe(merge_items(mats),dict(task=lab,unit='mean',mode=mode,offset=off,**n)))
            if len(cells)>1:
                short=merge_items(mats[::2]);long=merge_items(mats[1::2])
                diff={k:(v[0]-long[k][0],v[1].sub(long[k][1],fill_value=0))for k,v in short.items()}
                rows.extend(describe(diff,dict(task=lab,unit='12minus24',mode=mode,offset=off,**n)))
    f=pd.DataFrame(rows);f.to_csv(R/'move_profile.csv',index=False)
    print(f[(f.unit=='mean')&(f.endpoint=='B')&(f['mode']=='std')&(f.offset==0)][['task','compare','AB','BC','W','est','lo','hi','band6_lo','band6_hi']].round(4).to_string(index=False))
def words():
    A=load('ext_metrics')['assoc'];s=[];results=[];stats=[]
    for task in ['immediate','delayed','paz1','paz2','random']:
        xx=[];keys=split(task)
        for tag in keys:
            d=load_task(tag);x=d['X'];g=groups(x,A)
            y=outcomes(d['rank'])
            a,b,c=x[:,-3:].astype('int64').T
            partner=np.where(g['AB'],a,c)
            # exact identity and order of the strong pair, if there is one
            pair=np.where(g['AB'],a*1638+b,b*1638+c)
            xx.append(pd.DataFrame(dict(p=d['person'],cell=tag,L=x.shape[1],task=d['task'],session=d['session'],listnum=d['L'],
                a=a,b=b,c=c,mate=partner,side_pair=pair,unordered=np.minimum(b,partner)*1638+np.maximum(b,partner),
                label=np.select([g['AB'],g['BC'],g['W']],['AB','BC','W'],'-'),**y)))
        all=pd.concat(xx,ignore_index=True)
        for contrast,h,w in CONTRASTS:
            f=all[all.label.isin([h,w])].copy()
            f['immediate']=f.label==h
            for strategy,cols in [('B_length',['b','L']),('B_cell',['b','cell']),('person',['p','cell']),('B_person',['b','p','cell']),
                                   ('B_mate',['b','mate','L']),('B_mate_cell',['b','mate','cell']),('same_order',['side_pair','L']),('B_mate_person',['p','b','mate','L'])]:
                if strategy in ['B_mate','B_mate_cell','B_mate_person','same_order'] and w=='W':continue
                if len(keys)==1 and strategy in ['B_cell','B_mate_cell']:continue
                i=f.groupby(cols).ngroup().to_numpy();flag=f.immediate.to_numpy(dtype=float)
                n=np.bincount(i);m=np.bincount(i,weights=flag)
                keep=(m[i]>0)&(m[i]<n[i]);u=f[keep];r=i[keep]
                entry=dict(task=task,compare=contrast,by=strategy,cells=len(np.unique(r)),persons=u.p.nunique(),
                           B_words=u.b.nunique(),n_hi=int(flag[keep].sum()),n_lo=int(keep.sum()-flag[keep].sum()))
                s.append(entry)
                if min(entry['persons'],entry['B_words'],entry['cells'])<3:continue
                z=flag[keep]-m[r]/n[r];ss=z@z
                labels=['A','B','C']+(['first_member','second_member']if strategy=='same_order'else[])
                for metric in labels:
                    if metric=='first_member':y=np.where(u.immediate,u.B,u.A).astype(float)
                    elif metric=='second_member':y=np.where(u.immediate,u.C,u.B).astype(float)
                    else:y=u[metric].to_numpy(dtype=float)
                    v=y-np.bincount(r,weights=y)[r]/n[r];effect=z@v/ss
                    cluster2 = u.unordered if strategy.startswith('B_mate') else u.side_pair if strategy=='same_order' else u.b
                    interval=robust(y,flag[keep],z,ss,u.p.to_numpy(),u.b.to_numpy(),cluster2.to_numpy())
                    assert abs(effect-interval['est'])<1e-8
                    results.append(dict(**entry,endpoint=metric,**interval))
        f=all[all.label!='-']
        for method,terms in [('person_cell',['p','cell','task','session','listnum']),('words_cell',['cell','task','session','listnum','a','b','c']),
             ('full',['p','cell','task','session','listnum','a','b','c'])]:
            x=np.column_stack([f.label=='AB',f.label=='BC',f.A,f.B,f.C]).astype(float)
            z=residual_many(x,[f[key].to_numpy()for key in terms])
            gram=z[:,:2].T@z[:,:2]
            if np.linalg.eigvalsh(gram).min()<.1:continue
            inv=np.linalg.inv(gram)
            bet=inv@z[:,:2].T@z[:,2:]
            err=z[:,2:]-z[:,:2]@bet
            for lab,q in [('AB-W',[1,0]),('BC-W',[0,1]),('BC-AB',[-1,1])]:
                b=q@bet;k=z[:,:2]@inv@q
                for j,key in enumerate(['A','B','C']):
                    u=point(b[j],cluster(err[:,j]*k,f.p));v=point(b[j],cluster(err[:,j]*k,f.b))
                    stats.append(dict(task=task,by=method,n=len(x),compare=lab,metric=key,**u,B_lo=v['lo'],B_hi=v['hi']))
    pd.DataFrame(s).to_csv(R/'move_support.csv',index=False)
    pd.DataFrame(results).to_csv(R/'move_match.csv',index=False)
    pd.DataFrame(stats).to_csv(R/'move_adjusted.csv',index=False)
if __name__=='__main__':effects();words()
