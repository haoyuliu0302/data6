"""Compare model-generated lists to observed lists at the fixed actual K and first hit."""
from word_pair import *
def groupmean(code,y):
 return np.bincount(code,weights=y)/np.bincount(code)
def logor(cnt):
 return np.log(cnt[:,0]*cnt[:,1]/(cnt[:,2]*cnt[:,3]))
def pool_log(g,a,b,both,person):
 n=person.max()+1
 groups=4*person+g
 c=np.stack([np.bincount(groups,weights=x,minlength=4*n).reshape(n,4)for x in (both,1-a-b+both,a-both,b-both)],-1)
 summ=c.sum(0);val=logor(summ);infl=((c/summ)@np.array([1.,1.,-1.,-1.]))
 return val,infl
def streams(d,group,model,row,i,j,who,phase):
 # Collapse intrusions and repeats before marking consecutive correct outputs in this comparison.
 if model=='observed':
    y=d['rank'];newrank=np.argsort(np.argsort(np.where(y>0,y,32000),axis=1),axis=1)+1
    u,v=y[row,i],y[row,j];a=(u>0).astype(float);b=(v>0).astype(float);both=a*b
    f=(newrank[row,j]-newrank[row,i]==1)*both
    back=(newrank[row,i]-newrank[row,j]==1)*both
 else:
    with np.load(C/('simulation_'+phase+'_'+model+'.npz'))as z:
        p=z['inc'];s=z['seq'];r=int(z['draws'])
    a=p[row,i,i]/r;b=p[row,j,j]/r;both=p[row,i,j]/r;f=s[row,i,j]/r;back=s[row,j,i]/r
    del p,s
 assert np.min(both)>=0 and np.min(1.-a-b+both)>-1e-8
 assert np.max(f+back-both)<1.e-9
 return a,b,both,f,back
def test(phase='validation',models=('masked','add','joint')):
 d=quick(phase);x=d['X'];L=x.shape[1];a=norms(phase.startswith('ext'))[1]
 row,i,j,pair,h=makepairs(d,a,.70)
 adj=j-i==1;g=h.astype(np.int32)*2+adj;who=d['person'][row];n=who.max()+1
 ids0=describe([pair,row,(i*L+j).astype('int32')])
 raw=(adj&h).astype(float);w=center(raw,ids0);wt=w/(w@raw)
 store={};tables=[];ct=[]
 for key in ['observed']+list(models):
    u,v,q,fwd,bwd=streams(d,g,key,row,i,j,who,phase)
    desc=dict(both=q,any=u+v-q,M=(u+v)/2,joined=fwd+bwd,apart=q-fwd-bwd,forward=fwd,backward=bwd)
    for name,outcome in desc.items():
        pred=groupmean(g,outcome)
        rawg=np.bincount(g)
        z=(g==3)
        human_score=np.bincount(who[z],weights=outcome[z]-pred[3],minlength=n)/rawg[3]
        effect=wt@outcome
        # conditional on estimated fixed effects; residualize for main outcome tests
        infl=None
        if name in ['both','any','joined','apart','M']:
            err=center(outcome,ids0)-w*effect
            infl=np.bincount(who,weights=wt*err,minlength=n)
        store[key,name]=(pred[3],human_score,effect,infl)
        tables.append(dict(model=key,measure=name,low_far=pred[0],low_adj=pred[1],high_far=pred[2],high_adj=pred[3],interaction=effect))
    val,psi=pool_log(g,u,v,q,who)
    diff=np.array([1,-1,-1,1])
    tables.append(dict(model=key,measure='theta',low_far=val[0],low_adj=val[1],high_far=val[2],high_adj=val[3],interaction=val@diff))
    store[key,'theta']=(val[3],psi[:,3],val@diff,psi@diff)
    del u,v,q,fwd,bwd,desc,outcome
    print(key,round(store[key,'theta'][2],4),round(store[key,'both'][2],5),flush=True)
 for m in models:
    for key in ['M','any','both','joined','apart','theta']:
        for comp,idx in [('high_adj',0),('interaction',2)]:
            y=store['observed',key];x0=store[m,key]
            z=y[idx]-x0[idx];u=y[idx+1]-x0[idx+1]
            se=np.sqrt(u@u*n/(n-1))
            ct.append(dict(model=m,measure=key,scale=comp,observed=y[idx],sim=x0[idx],**coef_record(z,se,n)))
 pd.DataFrame(tables).to_csv(R/('search_cells_'+phase+'.csv'),index=False)
 pd.DataFrame(ct).to_csv(R/('search_discrepancies_'+phase+'.csv'),index=False)
if __name__=='__main__':test()
