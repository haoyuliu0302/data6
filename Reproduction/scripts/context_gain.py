"""Perturb the semantic input strength, without refitting any other parameters."""
import context_run as cm
from context_run import ct,ptr,np,ThreadPoolExecutor,pd,C,R
from context_diagnostics import matched,ranks
from end_start import order_stat,definitions,wmask,estimates
def shadow(inputs,theta,seeds,workers):
    z=inputs;X=np.ascontiguousarray(z['order'][:,:,:12]+1,dtype='int16')
    S=np.ascontiguousarray(z['matrix'],dtype='float32')
    dll=cm.loadlib()
    h=dll.first_races;h.argtypes=[ct.c_int]*4+[ct.c_void_p]*6;h.restype=ct.c_int
    output=np.zeros((len(X),16,30),'int16');probe=np.zeros((len(X),16,2),'int16')
    def work(i,j):
        x=h(j-i,16,12,len(S),ptr(X[i:j]),ptr(S),ptr(theta[i:j]),ptr(seeds[i:j]),ptr(output[i:j]),ptr(probe[i:j]));assert x==0
    edges=np.linspace(0,len(X),workers+1).astype(int)
    with ThreadPoolExecutor(workers)as th:
        jobs=[th.submit(work,u,v)for u,v in zip(edges[:-1],edges[1:])]
        for task in jobs:task.result()
    return output,probe
def run(reps=8,workers=5):
    inputs,X,human,pid=matched()
    P=cm.settings;ids=np.arange(len(inputs['actual12']));theta=P('printed',ids)
    use=inputs['actual12'];presented=inputs['order'][use][:,:12]+1
    reference=np.load(C/'cmr_printed.npy',mmap_mode='r')
    check=dict(X=X,person=pid,rank=human)
    high,sel=wmask(check,definitions());weight=sel.astype(float)
    from move_design import groups
    triple=groups(X,definitions()[0])
    out=[];curves=[];roles=[]
    audit=cm.P/'verify'/'gain_checks'
    audit.mkdir(parents=True,exist_ok=True)
    def collect(label,j,r,only_first=False):
        if label!='human':
            np.savez_compressed(audit/(label+'_'+str(j)+'.npz'),rank=r)
        stats=order_stat(r)
        result=estimates(stats,check,high,weight,'E2_12','all')
        q=(r==1).mean(0)
        for condition,mask in triple.items():
            v=(r[mask,-3:]==1).mean(0)
            roles.append(dict(name=label,rep=j,condition=condition,n=mask.sum(),A=v[0],B=v[1],C=v[2]))
        curves.append(dict(name=label,rep=j,pfr_mae=abs(q-(human==1).mean(0)).mean(),first_not_current=1-q.sum(),mean_recall=(r>0).mean()if not only_first else np.nan))
        for k in ['pen','last','total','net','q','last_recall','start_forward']:
            if only_first and k in ['last_recall','start_forward']:continue
            a=result[k][0]
            out.append(dict(name=label,rep=j,metric=k,strong=a['strong'],weak=a['weak'],contrast=a['est']))
    collect('human',0,human)
    for j in range(reps):
        seeds=np.asarray(6126701+j*65537+ids,dtype='uint64')
        y,which=shadow(inputs,theta,seeds,workers)
        assert np.array_equal(y,reference[j])
        collect('scale1',j,ranks(presented,y[use]))
        for k,name in [(0,'no_semantic_input_this_race'),(1,'first_race')]:
            winners=which[use][:,k];rr=(presented==winners[:,None]).astype('int16')
            collect(name,j,rr,True)
            if k:print('first-race reference agreement',j,float((winners==y[use][:,0]).mean()),flush=True)
        for strength in [0,.5,1.5,2]:
            def change(name,idx):
                v=P('printed',idx);v[:,8]*=strength
                return v
            cm.settings=change
            try:v=cm.project('printed',ids,seeds,workers=workers)
            finally:cm.settings=P
            collect('scale'+str(strength),j,ranks(presented,v[use]))
        print('gain',j+1,'/',reps,flush=True)
    pd.DataFrame(roles).to_csv(R/'move_gain.csv',index=False)
    q=pd.DataFrame(out);t=pd.DataFrame(curves)
    q.to_csv(R/'semantic_gain.csv',index=False);t.to_csv(R/'semantic_gain_positions.csv',index=False)
    print(q.pivot_table(index='name',columns='metric',values='contrast').round(4).to_string())
if __name__=='__main__':run()
