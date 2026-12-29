"""Score fixed, group-level PEERS rules on new people without target fitting."""
from b1_entry import *
from portable import make_design,norms,directed,models,probabilities,entry_run
def eval_batch(X,rank,A,G,F,params):
    z,(r,pos,order)=make_design(X,rank,params['words'],A,G,F)
    a,y,c,v,changed=z
    n,L=X.shape
    # Locate every candidate in each real history.
    last=order[r,pos];next0=order[r,pos+1];take=a[:-1]+y
    maps=np.full((len(y),L),-1,dtype=np.int64)
    maps[np.repeat(np.arange(len(y)),np.diff(a)),c[:,1]-14]=np.arange(len(c))
    assert np.array_equal(maps[np.arange(len(y)),next0],take)
    touch=np.zeros((n,L),int)-1;touch[r,pos]=np.arange(len(y))
    loss={};probs={}
    for m,key in enumerate(models):
        p=probabilities(z,params[key],m)
        loss[key]=-np.log2(p[take]);probs[key]=p
    base=pd.DataFrame(dict(row=r,slot=pos+2,changed=changed,**loss))
    records=[]
    for shift in (-1,1):
        other=next0+shift
        keep=np.flatnonzero((other>=0)&(other<L)&(maps[np.arange(len(y)),np.clip(other,0,L-1)]>=0))
        rows=r[keep];qpos=pos[keep];pre=last[keep]
        lo=np.minimum(next0[keep],other[keep]);hi=lo+1
        nxt=touch[rows,qpos+1];yes=nxt>=0
        partner=other[keep];cur=next0[keep]
        valid=np.maximum(nxt,0)
        i=maps[valid,partner];assert np.all(i[yes]>=0)
        spec=dict(row=rows,j=lo,slot=qpos+2,earlier=(cur==lo).astype(float),association=A[X[rows,lo],X[rows,hi]],continue0=yes,
             finished=np.where(yes,(next0[valid]==partner).astype(float),np.nan))
        for m,p in probs.items():
            q1=p[maps[keep,lo]];q2=p[maps[keep,hi]]
            spec['entry_'+m]=q1/(q1+q2)
            spec['next_'+m]=np.where(yes,p[i],np.nan)
        records.append(pd.DataFrame(spec))
    return base,pd.concat(records,ignore_index=True)
def dataframes(d,params,include):
    _,A,G,_=norms(True);F=directed(True)
    idx=np.flatnonzero(include);choices=[];entries=[]
    for low in range(0,len(idx),900):
        uu=idx[low:low+900];x=d['X'][uu];rank=d['rank'][uu]
        ch,en=eval_batch(x,rank,A,G,F,params)
        for f in [ch,en]:
            f['row']=uu[f.row.to_numpy()];f['subject']=d['person'][f.row.to_numpy()];f['task']=d['condition'][f.row.to_numpy()]
        choices.append(ch);entries.append(en)
    a,b=pd.concat(choices,ignore_index=True),pd.concat(entries,ignore_index=True)
    z=entry_obs(d);z=z[include[z.row.to_numpy()]]
    h=['row','j','earlier','association']
    pd.testing.assert_frame_equal(z[h].sort_values(h[:2]).reset_index(drop=True),b[h].sort_values(h[:2]).reset_index(drop=True),check_dtype=False)
    return a,b
def assess(d,tag,params,include):
    a,b=dataframes(d,params,include);out=[];conf=[]
    for label,mask in [('all',np.ones(len(a),bool)),('older_partner',a.changed),('remaining',~a.changed)]:
        w=a[mask]
        for x,z in [('static','direction'),('available','direction'),('available','static')]:
            out.append(dict(task=tag,subset=label,step='all_choices',candidate=x,reference=z,count=len(w),loss=w[x].mean(),ref_loss=w[z].mean(),**gap(w[z]-w[x],w.subject)))
    for sample,w0 in [('all',b),('none',b[b.task==3]),('deep',b[b.task==1]),('shallow',b[b.task==2])]:
        for typ,high in [('strong',w0.association>.70),('weak',w0.association<.14)]:
            w1=w0[high]
            if w1.empty:continue
            for scope,select,step,field in [('entry',w1,'entry','earlier'),('entry_and_next',w1[w1.continue0],'entry','earlier'),
                           ('completion',w1[w1.continue0],'next','finished')]:
                w=select
                if w.subject.nunique()<2:continue
                binary=w[field].to_numpy();loss={}
                for m in models:
                    p=w[step+'_'+m].to_numpy()
                    loss[m]=-np.log2(np.where(binary==1,p,1-p))
                    conf.append(dict(task=tag,sample=sample,pair=typ,step=scope,model=m,n=len(w),observed=binary.mean(),predicted=p.mean(),
                                     brier=np.mean((binary-p)**2),bits=loss[m].mean(),**gap(binary-p,w.subject)))
                for x,z in [('static','direction'),('available','direction'),('available','static')]:
                    out.append(dict(task=tag,subset=sample+'_'+typ,step=scope,candidate=x,reference=z,count=len(w),loss=loss[x].mean(),ref_loss=loss[z].mean(),**gap(loss[z]-loss[x],w.subject)))
    pred=pd.DataFrame(conf);scores=pd.DataFrame(out)
    pred.to_csv(R/(tag+'_zero_fit.csv'),index=False);scores.to_csv(R/(tag+'_zero_gain.csv'),index=False)
    print(tag,'new group, predictions',flush=True)
    print(pred[(pred['sample']=='all')&(pred.pair=='strong')][['step','model','n','observed','predicted','est','lo','hi','bits']].round(5).to_string(index=False),flush=True)
    print(scores[(scores.subset.isin(['all','older_partner','all_strong']))][['step','candidate','reference','subset','count','est','lo','hi']].round(6).to_string(index=False),flush=True)
def main():
    d=load('random_lists')
    assess(d,'random',load('frozen_group'),d['included'])
if __name__=='__main__':main()
