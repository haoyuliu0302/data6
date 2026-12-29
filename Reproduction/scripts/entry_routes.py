"""Decompose a common-denominator prediction discrepancy by where recall started."""
from context_compare import *
from order_design import data,indices
from b1_entry import residual,gap
def routes(Rank,r,i,correct_first):
    q=Rank;rnk=np.where(q>0,q,9999);L=q.shape[1]
    k=np.minimum(rnk[r,i],rnk[r,i+1])
    hit=k<9999;first=rnk[r,i]<rnk[r,i+1]
    if correct_first:initial=hit&(rnk.min(1)[r]==k)
    else:initial=(k==1)
    mid=hit&(~initial)&(q[r]==k[:,None]-1).any(1)
    broken=hit&~(initial|mid)
    side=np.where(first,1.,-1.)
    return np.array([hit,side*hit,initial,side*initial,mid,side*mid,broken,side*broken],dtype='float32')
def stage_scores(tmp,cell,who,tag,ref):
    row,i,high,w,pair=cell
    obs,sim=tmp;pid=who[row]
    areas={'all':i>=0,'head':i==0,'interior':(i>=1)&(i<=7),'tail':i>=8,'last_pair':i==10}
    out=[];parts=[]
    for region,ok in areas.items():
        for j,name in enumerate(['all','first','ongoing','break']):
            states=[];cps=[[],[],[],[]]
            for k,group in enumerate([high,~high]):
                temp=[];z=[]
                for idx,a in enumerate([obs,sim]):
                    m=w*(group&ok);base=w*group
                    lead=a[2*j+1]*.5
                    start=a[2*j]
                    denominator=base@a[0];div=m@start
                    contrib=(m@lead)/denominator
                    score=(m*lead-contrib*base*a[0])/denominator
                    frac=div/denominator
                    delta=(m@lead)/div if div>0 else np.nan
                    temp.append(contrib);z.append((frac,delta))
                    states.append(dict(role='human' if idx==0 else 'model',type='strong' if k==0 else 'weak',route_share=frac,earlier=delta+.5,
                         entry_count=float((start*(group&ok)).sum()),contribution=contrib))
                    cps[2*idx].append(contrib);cps[2*idx+1].append(score)
                p0,t0=z[0];p1,t1=z[1]
                parts.append(dict(variant=tag,initial=ref,zone=region,stage=name,relation='strong'if k==0 else 'weak',
                    human_share=p0,simulation_share=p1,human_early=.5+t0,simulation_early=.5+t1,
                    human_n=states[-2]['entry_count'],simulation_n=states[-1]['entry_count'],within=.5*(p0+p1)*(t0-t1),composition=.5*(t0+t1)*(p0-p1)))
            a=cps[0][0]-cps[0][1];b=cps[2][0]-cps[2][1];z=cps[1][0]-cps[1][1]-cps[3][0]+cps[3][1]
            out.append(dict(variant=tag,initial=ref,zone=region,stage=name,observed=a,predicted=b,**point(a-b,cluster(z,pid))))
    q=pd.DataFrame(out);t=pd.DataFrame(parts)
    for name in ('observed','predicted','est'):
        a=q[q.zone=='all'].set_index('stage')[name]
        assert abs(a['all']-a[['first','ongoing','break']].sum())<1.e-10
        for lab in a.index:
            np.testing.assert_allclose(q[q.zone.isin(['head','interior','tail'])&(q.stage==lab)][name].sum(),a[lab],atol=1.e-10)
    return q,t
def initial_summary(X,Y,who,A,tag):
    L=X.shape[1];allrows=[];raw=[]
    h=A[X[:,:-1],X[:,1:]]
    ii=np.broadcast_to(np.arange(L-1)[None,:],h.shape)
    use=(h>.7)|(h<.14)
    if L==24 and tag.startswith('paz'):use[:,11]=False
    for ref in ['recorded','valid']:
        z=Y==1 if ref=='recorded'else (np.where(Y>0,Y,9999)==np.where(Y>0,Y,9999).min(axis=1)[:,None])&(Y>0)
        for lab,mask in [('all',use),('first_pair',use&(ii==0)),('middle',use&(ii>=1)&(ii<L-4)),
                 ('tail',use&(ii>=L-4)),('last_pair',use&(ii==L-2))]:
            r,i=np.nonzero(mask);a=h[r,i]>.7;p=who[r]
            if a.sum()<5:continue
            e=z[r,i];l=z[r,i+1]
            # Standardize over study-start slots with both levels represented.
            counts=np.bincount(i);first=np.bincount(i,weights=a,minlength=L-1)
            n0=counts-first[:len(counts)];n1=first[:len(counts)]
            w=counts*n0*n1/np.maximum(1,counts**2)
            assert (n0*n1).sum()>0
            for kind,val,den in [('early',e,np.ones(len(r))),('late',l,np.ones(len(r))),
                ('any',e|l,np.ones(len(r))),('net',e.astype(float)-l.astype(float),np.ones(len(r))),
                ('conditional',e,e|l)]:
                mean=[];sums=[];nz=[]
                for sig in [a,~a]:
                    n=np.bincount(i,weights=sig,minlength=len(counts))
                    weight=sig*w[i]/np.maximum(n[i],1);base=weight@den
                    if base==0:break
                    mu=weight@val/base
                    mean.append(mu);sums.append(weight*(val-mu*den)/base)
                    nz.append(int(den[sig].sum()))
                if len(mean)!=2:continue
                score=sums[0]-sums[1]
                allrows.append(dict(task=tag,initial=ref,zone=lab,metric=kind,strong_n=nz[0],weak_n=nz[1],
                   strong=mean[0],weak=mean[1],**point(mean[0]-mean[1],cluster(score,p))))
    return allrows
def main():
    x,X,y,pid=matched()
    A=np.load(C/'ext_metrics.npz')['assoc']
    t=[];parts=[]
    for name in ['printed','square','mixed','modality','gaussian','literal']:
        sims=list(paths(x,name))
        for area in (['full','visual','auditory']if name=='printed' else ['full']):
            cell=cells(X,A,pid,x['audio'],'USF',area,True)
            for flag in ([False,True]if area=='full'and name=='printed'else [False]):
                Y=routes(y,*cell[:2],flag);Z=np.mean([routes(q,*cell[:2],flag)for q in sims],axis=0,dtype=float)
                key=name if area=='full'else name+'_'+area
                r,u=stage_scores([Y,Z],cell,pid,key,'valid'if flag else 'recorded')
                t.append(r);parts.append(u)
    tab=pd.concat(t);p=pd.concat(parts)
    tab.to_csv(R/'cmr_paths.csv',index=False)
    p.to_csv(R/'cmr_contributions.csv',index=False)
    print(tab.query('variant=="printed" and initial=="recorded"')[['zone','stage','observed','predicted','est','lo','hi']].round(4).to_string(index=False))
    vals=[]
    for key in ['delayed','immediate','random','switch']+[f'paz{e}{m}{L}'for e in (1,2)for m in ('v','a')for L in [12,24]]:
        d=data(key);vals.extend(initial_summary(d['X'],d['rank'],d['person'],A,key))
    pd.DataFrame(vals).to_csv(R/'first_responses.csv',index=False)
if __name__=='__main__':main()
