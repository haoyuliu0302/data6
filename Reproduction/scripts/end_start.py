"""Outcome checks using the fixed last two study positions. All exposures retained."""
from order_test import *
from word_balanced import balanced
from context_diagnostics import CONFIG,matched,paths
from scipy.stats import t
def all_schedules():
    ret=balanced()
    m=ret['pre']==0
    fields={k:v[m]for k,v in ret.items()}
    g=np.load(C/'transfer_index.npy')
    fields['modeled']=(g[fields['person']]>=0)
    fields['task']=fields['end']
    return fields
def load_task(tag):
    if tag.startswith('E2'):
        d=all_schedules()
        keep=d['task']==int(tag.split('_')[1])
        return {k:v[keep]for k,v in d.items()}
    d=data(tag)
    return d
def definitions():
    m=load('ext_metrics')
    input0=load('cmr_input')
    ids=input0['words']
    w=np.zeros_like(m['assoc'],float)
    w[ids[:,None],ids]=input0['matrix']
    return m['assoc'],load('author_was')['similarity'],w
def wmask(d,metrics,scope='all'):
    A,F,W=metrics
    x=d['X'];m=F if scope=='original'else W if scope=='word2vec'else A
    s=m[x[:,-2],x[:,-1]]
    high=s>.70;low=s<.14
    if scope=='word2vec':high=s>=.515;low=s<=.188
    use=(high|low)
    if scope=='clean':use&=(A[x[:,-3],x[:,-2]]<.4)
    if scope=='weak_previous':use&=(A[x[:,-3],x[:,-2]]<.14)
    if scope=='isolated':
        use&=(np.maximum(A[x[:,-2,None],x[:,:-2]],A[x[:,-1,None],x[:,:-2]]).max(1)<.4)
    return high,use
def order_stat(Y):
    a=Y[:,-2];b=Y[:,-1];reach=(a>0)|(b>0)
    pen=(a==1);last=(b==1);starts=pen|last
    p=np.where(Y>0,Y,10000).min(1)
    first_valid=(a==p)|(b==p)
    h=(pen&(b==2));rev=last&(a==2)
    lhit=b>0
    out=dict(pen=pen,last=last,total=starts,net=pen.astype(float)-last,earliest_three=(Y[:,-3]==1),
         q=pen,pair_reached=reach,pen_recall=a>0,last_recall=lhit,start_forward=h,start_backward=rev,other_last=lhit&~last&~h,
         other_pen=(a>0)&~pen&~rev,valid_pen=a==p,valid_last=b==p,valid_q=a==p,valid_total=first_valid,
         both=(a>0)&(b>0))
    return {k:v.astype(float)for k,v in out.items()}
def ratio_weights(x,used):
    a=x[:,-2].astype(int);b=x[:,-1].astype(int);fold=a<b
    ids=np.minimum(a,b)*1638+np.maximum(a,b)
    code=np.unique(ids,return_inverse=True)[1]
    n=np.bincount(code,weights=used);h=np.bincount(code,weights=used&fold)
    weight=np.where(fold,n[code]-h[code],h[code])/np.maximum(n[code],1)
    return weight*used
def estimates(out,d,high,weight,tag,label):
    info={};n=len(high);sub=d['person']
    x=d['X']
    y=np.minimum(x[:,-2],x[:,-1]).astype('int64')*1638+np.maximum(x[:,-2],x[:,-1])
    cnt=[int(((weight>0)&k).sum())for k in [high,~high]]
    if min(cnt)<3:return info
    for name,val in out.items():
        den=out['total']if name=='q'else out['valid_total']if name=='valid_q'else np.ones(n)
        sums=[];means=[];count=[]
        for k in [high,~high]:
            w=k*weight;total=w@den
            if total<1.e-8:break
            avg=(w@val)/total
            psi=w*(val-avg*den)/total
            sums.append(psi);means.append(avg)
            count.append(float(den[w>0].sum()))
        if len(sums)!=2:continue
        v=means[0]-means[1];z=sums[0]-sums[1]
        keep=weight>0
        w1=cluster(z[keep],sub[keep]);w2=cluster(z[keep],y[keep])
        if min(len(w1),len(w2))<2:continue
        w2p=point(v,w2)
        rec=dict(tag=tag,scope=label,metric=name,strong_lists=cnt[0],weak_lists=cnt[1],strong_n=count[0],weak_n=count[1],
                  strong=means[0],weak=means[1],**point(v,w1),word_lo=w2p['lo'],word_hi=w2p['hi'])
        info[name]=(rec,pd.Series(z[keep]).groupby(sub[keep]).sum())
    assert abs(info['pen'][0]['est']+info['last'][0]['est']-info['total'][0]['est'])<1.e-9
    assert abs(info['last'][0]['est']+info['start_forward'][0]['est']+info['other_last'][0]['est']-info['last_recall'][0]['est'])<1.e-9
    return info
def regress(d,tag,metrics):
    x=d['X'];L=x.shape[1];p=d['person'];A=metrics[0]
    h,u=wmask(d,metrics)
    f=order_stat(d['rank']);xkey=x[:,-2];ykey=x[:,-1]
    if tag=='random' and sum(h&u)<12:return []
    # Same controls across the three linear outcomes. Fixed effects for participant,
    # both study identities, cell-specific task, serial list number and prior-neighbor bins.
    keys=[p,xkey,ykey,d['task'],d['L'],d['session'],np.searchsorted([.14,.4,.7],A[x[:,-3],x[:,-2]])]
    if tag=='immediate':
        task=quick_tasks()
        keys.extend([task[:,-1],task[:,-2]])
    if tag.startswith('E2')or tag=='switch':keys=keys[:3]+[d['task']]
    if tag=='switch':return [dict(tag=tag,metric='all',n=int(u.sum()),status='excluded: separate instruction comparison')]
    keys=[k[u]for k in keys]
    labels=['pen','last','net','last_recall','total','start_forward']
    matrix=np.column_stack([h]+[f[k] for k in labels])[u]
    fit=residual_many(matrix,keys)
    z=fit[:,0];den=z@z
    if den<.01:
        return [dict(tag=tag,metric=k,high=h[u].sum(),n=u.sum(),info=den,status='not estimable: residual information below 0.01')for k in labels]
    out=[]
    for c,name in enumerate(labels):
        y0=fit[:,c+1];b=z@y0/den
        score=z*(y0-z*b)/den
        out.append(dict(tag=tag,metric=name,high=h[u].sum(),n=u.sum(),info=den,**point(b,cluster(score,p[u]))))
    return out
def quick_tasks():
 return load('trials_ext1')['task']
def blend(entries,keys,group,scope):
    rows=[]
    for m in ['pen','last','net','total','q','earliest_three','last_recall','start_forward','other_last','pen_recall','start_backward','both','valid_q']:
        if not all(m in entries[(k,scope)]for k in keys):continue
        z=[entries[(k,scope)][m]for k in keys]
        def avg(term):return np.mean([u[0][term]for u in z])
        scores=pd.concat([u[1]for u in z],axis=1).fillna(0)
        rows.append(dict(tag=group,scope=scope,metric=m,
               strong_n=sum(u[0]['strong_n']for u in z),weak_n=sum(u[0]['weak_n']for u in z),strong=avg('strong'),weak=avg('weak'),**point(avg('est'),scores.mean(1).to_numpy())))
    return rows
def cmr_tail(metrics):
    x,X,y,p=matched();d=dict(X=X,rank=y,person=p)
    groups={'all':np.ones(len(X),bool),'visual':~x['audio'][p],'auditory':x['audio'][p]}
    out=[]
    ht=order_stat(y)
    for config in CONFIG:
        sampled=[order_stat(v)for v in paths(x,config)]
        avg={k:np.mean([v[k]for v in sampled],axis=0)for k in ht}
        for name,u in (groups.items()if config=='printed'else [('all',groups['all'])]):
            for scope in (['all','clean','word2vec','balanced']if name=='all'and config=='printed'else ['all']):
                high,take=wmask(d,metrics,scope);take&=u
                weight=ratio_weights(X,take)if scope=='balanced'else take.astype(float)
                h=estimates(ht,d,high,weight,name,scope);m=estimates(avg,d,high,weight,name,scope)
                for k in sorted(h.keys()&m.keys()):
                    r,a=h[k];s,b=m[k];v=r['est']-s['est']
                    gap=point(v,a.subtract(b,fill_value=0).values)
                    out.append(dict(model=config,modality=name,scope=scope,metric=k,high_n=r['strong_n'],weak_n=r['weak_n'],
                        high=r['strong'],low=r['weak'],pred_high=s['strong'],pred_low=s['weak'],observed=r['est'],prediction=s['est'],**gap))
    g=pd.DataFrame(out);g.to_csv(R/'end_cmr.csv',index=False)
    print(g[(g.model=='printed')&(g.modality=='all')&(g.scope=='all')&g.metric.isin(['pen','last','total','q','net','last_recall','start_forward'])].round(4).to_string(index=False),flush=True)
def main():
    m=definitions();cases=['delayed','immediate','random','switch','E2_0','E2_8','E2_16']+[f'paz{g}{d}{k}'for g in [1,2]for d in ('v','a') for k in (12,24)]
    tab=[];reg=[];index={};time=[]
    for tag in cases:
        d=load_task(tag);x=d['X'];y=d['rank'];out=order_stat(y)
        reg+=regress(d,tag,m)
        for scope in ['all','clean','weak_previous','isolated','original','balanced']+(['word2vec']if tag.startswith('paz')else [])+(['modeled']if tag.startswith('E2')else []):
            h,u=wmask(d,m,scope)
            if scope=='modeled':u&=d['modeled']
            weights=ratio_weights(x,u)if scope=='balanced'else u.astype(float)
            s=estimates(out,d,h,weights,tag,scope)
            tab.extend([v[0]for v in s.values()]);index[tag,scope]=s
        print(tag,'ok',flush=True)
    summary=[]
    for g in ('paz1','paz2'):
        keys=[k for k in cases if k.startswith(g)]
        for scope in ['all','clean','weak_previous','isolated','original','balanced','word2vec']:
            summary+=blend(index,keys,g,scope)
    for scope in ['all','modeled']:
        for name in ['q','net','total','pen','last','last_recall','start_forward']:
            group=[index[key,scope][name]for key in ('E2_0','E2_8','E2_16')]
            w=np.array([1,-.5,-.5]);effects=np.array([u[0]['est']for u in group]);mu=w@effects
            psi=pd.concat([u[1]for u in group],axis=1).fillna(0).to_numpy()@w
            time.append(dict(scope=scope,metric=name,immediate=effects[0],delay8=effects[1],delay16=effects[2],**point(mu,psi)))
    for k,t in [('end_unconditional',tab),('end_adjusted',reg),('end_program',summary),('end_delay',time)]:pd.DataFrame(t).to_csv(R/(k+'.csv'),index=False)
    cmr_tail(m)
if __name__=='__main__':main()
