"""Restricted odds and timing checks. Exploratory conditional diagnostics."""
from move_design import *
def build(label,A):
    rows=[]
    if label.startswith('paz'):
        tm=load('intervals');lay=load('paz_scored')
    for name in split(label):
        d=load_task(name)
        x=d['X'];r=d['rank'];p=d['person']
        g=groups(x,A);abc=outcomes(r)
        k=dict(cell=name,person=p,word=x[:,-2],letter=x[:,-1],session=d['session'],task=d['task'],trial=d['L'],
               condition=np.select([g[s]for s in ['W','AB','BC']],['W','AB','BC'],'unused'),**abc)
        if label.startswith('paz'):
            u=(lay['exp']==int(label[-1]))&(lay['audio']==(name[4]=='a'))&(lay['length']==int(name[5:]))
            assert np.array_equal(lay['X'][u,:x.shape[1]],x)
            k.update(ab=tm['ab'][u],bc=tm['bc'][u],modality=name[4])
        if name=='immediate':
            a,b,c=quick_tasks()[:,-3:].astype('int64').T
            k.update(pattern=(a+2)*100+(b+2)*10+c+2,switchAB=(a!=b),switchBC=(b!=c))
        rows.append(pd.DataFrame(k))
    q=pd.concat(rows,ignore_index=True);return q[q.condition!='unused'].copy()
def mh(q,study,link,metric,y1,y0,control):
    m=(q.condition.isin(['W',link])&(y1|y0)).to_numpy()
    u=q[m];idx=u.groupby(control).ngroup().to_numpy()
    cluster_key='word' if 'word'in control else 'person'
    pid=np.asarray(u.groupby(control)[cluster_key].first())
    assert np.array_equal(u[cluster_key],pid[idx])
    hi=u.condition.eq(link).to_numpy();pos=np.asarray(y1)[m]
    a,b,c,d=[np.bincount(idx,weights=i&j)for i,j in [(hi,pos),(hi,~pos),(~hi,pos),(~hi,~pos)]]
    n=a+b+c+d;X=a*d/n;Y=b*c/n
    good=(X+Y)>0
    info=dict(study=study,link=link,test=metric,by='_'.join(control),rows=len(u),cells=len(pid),discordant_cells=int(good.sum()),
              informative_units=len(np.unique(pid[good])),forward=int(a@d),opposite=int(b@c),numerator=X.sum(),denominator=Y.sum(),unit=cluster_key)
    if min(X.sum(),Y.sum())==0 or good.sum()<3:return info
    ev=np.log(X.sum()/Y.sum());ps=cluster(X/X.sum()-Y/Y.sum(),pid)
    stats=point(ev,ps);band=t.ppf(1-.05/6,len(ps)-1)*stats['se']
    return dict(**info,**stats,OR=np.exp(ev),lower_OR=np.exp(stats['lo']),upper_OR=np.exp(stats['hi']),
        band3_lo=ev-band,band3_hi=ev+band)
def odds():
    a=load('ext_metrics')['assoc'];result=[]
    for study in ['immediate','paz1','paz2','delayed','random']:
        q=build(study,a)
        schemes=[['person','cell'],['word','cell'],['person','cell','task']]
        if study=='immediate':schemes+=[['person','cell','pattern'],['person','cell','session']]
        for link in ['AB','BC']:
            early=q[link[0]];late=q[link[1]]
            outside=~(early|late);third=q['C'if link=='AB'else'A']
            for met,x,y in [('late_vs_unpaired',late,third),('late_vs_outside',late,outside),
                      ('early_vs_outside',early,outside),('early_vs_late',early,late)]:
                for ctrl in schemes:
                    result.append(mh(q,study,link,met,x,y,ctrl))
    out=pd.DataFrame(result);out.to_csv(R/'move_mh.csv',index=False)
    print(out[(out.link=='AB')&(out['by']=='person_cell')&out.test.str.startswith('late_')][['study','test','discordant_cells','forward','opposite','OR','lower_OR','upper_OR','band3_hi']].round(3).to_string(index=False))
def count(q,m,y):
    if not m.sum():raise ValueError("Empty timing subset")
    p=y[m].mean();scores=(m*(y-p)/m.sum()).groupby(q.person).sum()
    return p,scores
def timing():
    a=load('ext_metrics')['assoc'];summary=[];support=[];adjust=[]
    for study in ['paz1','paz2','immediate']:
        q=build(study,a)
        if study=='immediate':
            q['ab']=0;q['bc']=0
            variants={'all':np.ones(len(q),bool),'same_task':~(q.switchAB|q.switchBC)}
        else:
            variants={'all':np.ones(len(q),bool),'regular':q.ab.between(700,1400)&q.bc.between(700,1400)}
        for name,m in variants.items():
            d=q[m].copy()
            flags=['any']
            if study!='immediate':
                flags.extend(['AB_shorter','BC_shorter'])
            info={}
            for cat in flags:
                for cell,l in d.groupby('cell'):
                    ok=(l.ab<l.bc)if cat=='AB_shorter'else(l.bc<l.ab)if cat=='BC_shorter'else np.ones(len(l),bool)
                    k=l[ok]
                    n=k.condition.value_counts()
                    support.append(dict(study=study,sample=name,timing=cat,cell=cell,W=n.get('W',0),AB=n.get('AB',0),BC=n.get('BC',0),
                      median_ab=k.ab.median(),median_bc=k.bc.median(),med_abs_gap=(k.ab-k.bc).abs().median()))
                    terms={}
                    for cond in ['W','AB','BC']:
                        u=l.condition.eq(cond)&ok
                        for key in ['B','A','C']:
                            terms[cond,key]=count(l,u,l[key])
                    for lab,p1,p0 in CONTRASTS:
                        for key in ['B','A','C']:
                            v,w=terms[p1,key],terms[p0,key]
                            terms[lab,key]=(v[0]-w[0],v[1]-w[1])
                    info[cat,cell]=terms
            modes=['both']if study=='immediate'else['both','a','v']
            for mod in modes:
                allterms={}
                for cat in flags:
                    stats=merge_items([obj for (label,cell),obj in info.items()if label==cat and(mod=='both'or cell[4]==mod)])
                    for (k,target),(v,s) in stats.items():
                        allterms[cat,k,target]=(v,s)
                        summary.append(dict(study=study,sample=name,mod=mod,timing=cat,contrast=k,metric=target,**point(v,s.to_numpy())))
                if study!='immediate':
                    for lab,k0,k1 in [('opposed','AB_shorter','BC_shorter'),('aligned','BC_shorter','AB_shorter')]:
                        x,s=allterms[k0,'BC-W','B'];z,b=allterms[k1,'AB-W','B']
                        summary.append(dict(study=study,sample=name,mod=mod,timing=lab,contrast='difference_in_differences',metric='B',**point(x-z,s.sub(b,fill_value=0).to_numpy())))
                    for con in ['W','BC-AB']:
                        v,s=allterms['BC_shorter',con,'B'];z,b=allterms['AB_shorter',con,'B']
                        summary.append(dict(study=study,sample=name,mod=mod,timing='BC_shorter_minus_AB_shorter',contrast=con,metric='B',**point(v-z,s.sub(b,fill_value=0).to_numpy())))
            keys=[d.person,d.cell,d.task,d.trial]
            if study=='immediate':keys.extend([d.pattern,d.session])
            else:
                keys.extend([np.clip(d.ab//50,14,28),np.clip(d.bc//50,14,28),np.sign(d.ab-d.bc)])
            z=residual_many(np.column_stack([d.condition=='AB',d.condition=='BC',d.B]),keys)
            mat=z[:,:2];y=z[:,2];inv=np.linalg.inv(mat.T@mat);bet=inv@mat.T@y
            for con,v in [('BC-AB',[-1,1]),('BC-W',[0,1]),('AB-W',[1,0])]:
                psi=(mat@inv@v)*(y-mat@bet)
                adjust.append(dict(study=study,sample=name,contrast=con,**point(bet@v,cluster(psi,d.person))))
    df=pd.DataFrame(summary);df.to_csv(R/'move_timing.csv',index=False)
    pd.DataFrame(support).to_csv(R/'move_clock_support.csv',index=False)
    pd.DataFrame(adjust).to_csv(R/'move_clock_adjusted.csv',index=False)
    print(df[(df.metric=='B')&df['sample'].eq('all')&df['mod'].eq('both')&df.contrast.isin(['BC-AB','difference_in_differences'])][['study','timing','contrast','est','lo','hi']].round(4).to_string(index=False))
if __name__=='__main__':odds();timing()
