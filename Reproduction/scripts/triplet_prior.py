"""Exact endpoint overlap with Peled & Luria Exp. 2. Public positions are those in the scoring matrix."""
from b1_entry import *
def calc():
    tab=load('triplets')['table']
    rows=[]
    for mode in ['all_labels','unique_histories']:
        take=np.ones(len(tab),bool) if mode=='all_labels' else tab[:,0]==tab[:,1]
        val=tab[take&(tab[:,3]!=2)]
        for subset in ['all_trials','six_hits']:
            u=val if subset=='all_trials' else val[np.max(val[:,4:],axis=1)<9]
            pos=u[:,4:]
            g=(u[:,3]==3);p=u[:,1]
            assert set(u[:,3])=={1,3}
            A,B,L=pos[:,3:].T;one=(A==1)|(B==1)|(L==1)
            both=(B==1)&(L==2)
            outcomes={'start4':A==1,'start5':B==1,'start6':L==1,'start456':one,
                'direct456':(A==1)&(B==2)&(L==3),'direct56':both,
                'share4':A==1,'share5':B==1,'share6':L==1,'other6':(L!=9)&(L!=1)&~both}
            if subset=='all_trials':
                outcomes.update({'hit6':L!=9,'hit4':A!=9,'hit5':B!=9})
            for name,y in outcomes.items():
                valid=one if name.startswith('share') else np.ones(len(y),bool)
                info=dict(histories=mode,subset=subset,endpoint=name,participants=len(np.unique(u[:,0])))
                psi=np.zeros(len(u))
                for label,c,s in [('T2',g,1),('NT',~g,-1)]:
                    use=c&valid
                    m=y[use].mean()
                    psi[use]=s*(y[use]-m)/use.sum()
                    info.update({label:m,label+'_n':int(use.sum()),label+'_num':int(y[use].sum())})
                rows.append(dict(**info,**point(info['T2']-info['NT'],cluster(psi,p))))
    out=pd.DataFrame(rows)
    cfg=out[(out.histories=='all_labels')&(out.subset=='six_hits')&out.endpoint.str.startswith('share')]
    print('all labels NT perfect lists (4,5,6):',cfg.NT_num.tolist(),cfg.NT.round(4).tolist())
    print(out[(out.histories=='unique_histories')&(out.subset=='all_trials')][['endpoint','T2_n','NT_n','T2','NT','est','lo','hi']].round(4).to_string(index=False))
    out.to_csv(R/'triplet_prior.csv',index=False)
if __name__=='__main__':calc()
