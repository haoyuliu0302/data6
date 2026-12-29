"""Ablations on strictly identical training and test risk sets.
Fit 'one shared interaction' after moving different coefficients from the population to each person.
"""
from personal import *
from pathlib import Path
def buildsoft():
 src=P/'scripts'/'personal_soft.cpp';win=platform.system()=='Windows'
 dst=C/('personal_soft.dll'if win else 'libpersonal_soft.so')
 if not dst.exists()or src.stat().st_mtime>dst.stat().st_mtime:
    subprocess.run(['g++','-O3','-std=c++17','-shared']+(['-static-libgcc','-static-libstdc++']if win else ['-fPIC'])+[str(src),'-o',str(dst)],check=True)
 h=ct.CDLL(str(dst));h.choice.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*7+[ct.c_int,ct.c_void_p,ct.c_int]
 h.choice.restype=ct.c_double
 return h
softlib=buildsoft()
def soft_obj(x,pars,target=None,extra=True,loss_free=False):
 starts,pick,idx,mat=x;g=np.zeros(65)
 if target is None:weights=np.zeros(len(idx));action=1
 else:weights=target;action=2
 loss=softlib.choice(len(pick),2 if extra else 0,ptr(starts),ptr(pick),ptr(idx),ptr(mat),ptr(pars),ptr(g),None,int(loss_free),ptr(weights),action)
 if action==1:
    assert np.max(abs(np.add.reduceat(weights,starts[:-1])-1))<1.e-9
    return weights
 return loss,g
def getsets(phase='both',split=11,minimum=6):
 tr=[];te=[];persons=[]
 for label in (['development','validation']if phase=='both'else [phase]):
    d=quick(label);_,A,G,_=norms()
    for w in np.unique(d['person']):
        sess=np.unique(d['session'][d['person']==w])
        if sum(sess<split)<minimum or sum(sess>=split)==0:continue
        tr.append(features(d,w,A,G,True,split));te.append(features(d,w,A,G,False,split));persons.append((label,w))
 return tr,te,persons
timefields=list(range(14))
semfields=list(range(38,56))
nuisance=list(range(14,38))+list(range(56,62))+[64]
structures={'pool':[],'T':timefields,'S':semfields,'TS':timefields+semfields,'other':nuisance,'all':timefields+semfields+nuisance}
def maps(N,structure):
 m=np.tile(np.arange(65),(N,1));cols=structures[structure]
 m[:,cols]=65+np.arange(N*len(cols)).reshape(N,len(cols))
 return m
def pack(x,ids):
 return np.bincount(ids.ravel(),weights=x.ravel())/np.maximum(1,np.bincount(ids.ravel()))
def joint(train,structure='TS',extra=False,init=None,soft=None,noerror=False):
 n=len(train);ix=maps(n,structure)
 z=np.zeros((n,65));z[:,64]=.02
 if init is not None:z[:]=init
 if noerror:z[:,64]=0.
 if not extra:z[:,62]=0.
 base=pack(z,ix);active=np.unique(ix)
 codes=np.bincount(ix.ravel());dim=len(base)
 gamma=np.ones(dim)*.75
 gamma[ix[:,64]]=0.
 sc=1/np.sqrt(np.maximum(1,codes));sc[ix[:,64]]*=.075
 sc[ix[:,56:62]]*=.55
 bounds=[(-20/s,20/s)for s in sc]
 for k in np.unique(ix[:,64]):bounds[k]=(0.,0. if noerror else .995/sc[k])
 if not extra:bounds[62]=(0.,0.)
 def fg(theta):
    v=theta*sc;pars=v[ix]
    ll=0;gradient=np.zeros_like(pars)
    for i,x in enumerate(train):
        if soft is not None:val,u=soft_obj(x,pars[i],soft[i],extra,noerror)
        else:val,u,_=run(x,pars[i],'extra' if extra else 'mult')
        ll+=val;gradient[i]=u
    g=np.bincount(ix.ravel(),weights=gradient.ravel())
    if noerror:g[np.unique(ix[:,64])]=0
    return ll+.5*(gamma*v)@v,sc*(g+gamma*v)
 result=minimize(fg,base/sc,method='L-BFGS-B',jac=True,bounds=bounds,options={'maxiter':500,'ftol':1e-11,'gtol':.00001,'maxcor':24})
 if not result.success:raise ValueError(result.message)
 v=result.x*sc;pars=v[ix]
 return pars,dict(structure=structure,extra=extra,synth=soft is not None,eps_fixed=noerror,
         x=pars[0,62],iterations=result.nit,eps=np.mean(pars[:,64]),sdT=np.std(pars[:,0]-pars[:,6]),sdS=np.std(pars[:,47]-pars[:,39]),training=result.fun)
def summary(test,pars,kind,extra):
 out=[]
 for i,x in enumerate(test):
    v=pars[i]
    _,_,a=run(x,v,'extra'if extra else 'mult',score=True)
    ll,p,y,n,m,f=a.T
    for lab,h in [('all',n>=0),('overlap',n>0),('many',(n>0)&(m>=15)),('back',(n==1)&(f<0)),('ahead',(n==1)&(f>0))]:
        out.append(dict(person=i,model=kind,scope=lab,n=int(h.sum()),loss=ll[h].sum(),p=p[h].sum(),y=y[h].sum(),
                        brier=((p-y)**2)[h].sum()))
 return pd.DataFrame(out)
def report(tab,comps,label):
 records=[]
 for lab,group in tab.groupby('scope'):
    variants={k:y.sort_values('person') for k,y in group.groupby('model')}
    for m,b in comps:
        if m not in variants or b not in variants:continue
        x=variants[m];ref=variants[b];den=x.n.to_numpy()
        assert np.array_equal(ref.n.to_numpy(),den)
        for v in ['loss','brier']:
            comp=difference(ref[v].to_numpy()-x[v].to_numpy(),den)
            records.append(dict(scope=lab,measure=v,mode=m,base=b,
                 better=x[v].sum()/den.sum(),comparison=ref[v].sum()/den.sum(),
                 model_p=x.p.sum()/den.sum(),base_p=ref.p.sum()/den.sum(),actual=x.y.sum()/den.sum(),**comp))
 out=pd.DataFrame(records)
 out.to_csv(R/(label+'.csv'),index=False)
 print(out[(out.scope=='overlap')&(out.measure=='loss')][['mode','base','est','lo','hi','p','model_p','base_p','actual']].round(4).to_string(index=False),flush=True)
 return out
def test_soft(x):
 rng=np.random.default_rng(61)
 p=rng.normal(size=65,scale=.4);p[64]=.02
 target=soft_obj(x,p,extra=False);ll,g=soft_obj(x,p,target,True)
 old=p.copy();old[62]=0.
 assert abs(soft_obj(x,old,target,True)[1]).max()<1.e-6
 d=rng.normal(size=len(p));h=1e-6
 numeric=(soft_obj(x,p+d*h,target,True)[0]-soft_obj(x,p-d*h,target,True)[0])/(2*h)
 assert abs(numeric-g@d)<1e-4
 print('Passed conditional soft target and gradient checks',flush=True)
def run_all(keys):
 tr,te,who=getsets();test_soft(tr[0])
 stamp=time.monotonic();scores=[];params={};diagnostics=[];comparisons=[]
 for struct in keys:
    for extra in (False,True):
        which=struct+('_x' if extra else '')
        f=C/('bridge_'+which+'.npz')
        if f.exists():
            old=np.load(f);p=old['coef'];dd=json.loads(str(old['diag']))
        else:
            init=params.get(struct if extra else 'pool')
            p,dd=joint(tr,struct,extra,init=init)
            np.savez(f,coef=p,diag=json.dumps(dd,default=lambda x:x.item()))
        diagnostics.append(dd);params[which]=p
        scores.append(summary(te,p,which,extra))
        print(which,dd['iterations'],np.round(dd['x'],4),round(time.monotonic()-stamp,1),flush=True)
        if extra:comparisons.append((which,struct))
        pd.DataFrame(diagnostics).to_csv(R/'bridge_fit.csv',index=False)
 if 'TS' in params:
    alternate=params['TS'][np.roll(np.arange(len(te)),1)]
    scores.append(summary(te,alternate,'rotated',False))
    comparisons+= [('TS','rotated'),('TS','pool_x'),('TS','pool'),('TS','T'),('TS','S'),('all','TS')]
 tab=pd.concat(scores,ignore_index=True)
 tab.to_csv(C/'bridge_by_person.csv',index=False)
 report(tab,comparisons,'bridge_scores')
if __name__=='__main__':
 run_all(sys.argv[1:]or ['pool','TS','T','S','other','all'])
