"""Simulate the published 12-word calibration without response-dependent starting or stopping."""
from pathlib import Path
import os,sys,numpy as np,pandas as pd,json,time,subprocess,ctypes as ct,platform
from concurrent.futures import ThreadPoolExecutor
from new_data import C,P,R
def loadlib():
    src=P/'scripts'/'context_route.cpp';win=platform.system()=='Windows'
    dll=C/('context_route.dll'if win else 'libcontext_route.so')
    if not dll.exists() or dll.stat().st_mtime<src.stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared']+(['-static-libgcc','-static-libstdc++']if win else ['-fPIC'])+[str(src),'-o',str(dll)],check=True)
    lib=ct.CDLL(str(dll));lib.group_run.argtypes=[ct.c_int]*4+[ct.c_void_p]*4+[ct.c_int,ct.c_void_p];lib.group_run.restype=ct.c_int
    return lib
def settings(name,ids):
    original=json.loads((C/'cmr_center.json').read_bytes())
    theta=np.array([.439,.206,.165,.533,2.515,.536,.069,.007,1.912,.691,7.682,.842,.022,.063])
    if name in ('literal','square','highprec'):
        theta=np.array(original['fit101'])
        if name=='square':theta[7]**=2
        if name=='highprec':theta[7]=.007
    pars=np.broadcast_to(theta,(len(ids),14)).copy()
    if name=='modality':
        a=np.load(C/'cmr_input.npz')['audio'][ids]
        pars[:,0]=np.where(a,.457,.427);pars[:,3]=np.where(a,.569,.518)
    return pars
def ptr(z):
    assert z.flags.c_contiguous
    return ct.c_void_p(z.ctypes.data)
def project(name,ids,seeds,mode=None,workers=4):
    lib=loadlib();f=np.load(C/'cmr_input.npz')
    k=24 if name=='mixed'else 12
    x=np.ascontiguousarray(f['order'][ids,:,:k]+1,dtype='int16')
    S=np.ascontiguousarray(f['matrix'],dtype='float32');g=settings(name,ids)
    if mode is None:mode=1 if name=='gaussian' else 0
    y=np.zeros((len(ids),16,30),dtype=np.int16)
    if mode==2:workers=1
    def run(low,high):
        rc=lib.group_run(high-low,16,k,len(S),ptr(x[low:high]),ptr(S),ptr(g[low:high]),ptr(seeds[low:high]),mode,ptr(y[low:high]))
        if rc:raise ValueError(rc)
    edges=np.linspace(0,len(x),workers+1).astype(int)
    with ThreadPoolExecutor(workers)as pool:
        jobs=[pool.submit(run,int(a),int(b))for a,b in zip(edges[:-1],edges[1:])if b>a]
        for t in jobs:t.result()
    return y
def ranks(x,y):
    n,l=x.shape
    assert ((x>0).sum(1)==l).all()
    m=(x[:,:,None]==y[:,None,:])
    return np.where(m.any(2),m.argmax(2)+1,0).astype('int16')
def baseline_curve(y,ids):
    f=np.load(C/'cmr_input.npz');src=json.loads((C/'cmr_center.json').read_bytes())
    X=f['order'][ids,:,:12]+1;selector=f['actual12'][ids]
    r=ranks(X.reshape(-1,12),y.reshape(-1,30))
    measures={}
    for sub,mask in [('all',np.ones(len(r),bool)),('matched',selector.ravel())]:
        t=r[mask]
        for lab,mu in [('spc',(t>0).mean(0)),('pfr',(t==1).mean(0))]:
            measures[sub+'_'+lab]=mu.tolist()
            for tag,key in [('archive','center'),('behavior','published_targets')]:
                d=mu-np.array(src[key][lab]);measures[sub+'_'+lab+'_'+tag+'_mae']=float(abs(d).mean());measures[sub+'_'+lab+'_'+tag+'_max']=float(abs(d).max())
    return measures
def refcheck(label,ref,n,seed):
    raw=np.load(P/'verify'/'cmr_reference'/('reference_'+ref+'_'+str(n)+'_'+str(seed)+'.npz'))
    ids=raw['ordered'];target=raw['result'];start=time.monotonic()
    y=project(label,ids,np.asarray(seed+ids,dtype='uint64'),2)
    valid=(target>0)|(y>0)
    save=P/'verify'/'cmr_reference'
    save.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(save/('port_'+label+'_'+str(n)+'_'+str(seed)+'.npz'),ordered=ids,result=y)
    print(label,n,'elapsed',round(time.monotonic()-start,2),'same reported id slots',round(np.mean(y[valid]==target[valid]),4),flush=True)
    real=baseline_curve(target,ids);ind=baseline_curve(y,ids)
    paired=project(label,ids,np.asarray(seed+ids,dtype='uint64'))
    alt=baseline_curve(paired,ids)
    print('ref, port, alt',np.round([np.mean(d['all_spc'])for d in [real,ind,alt]],4))
    print('pfr MAE vs reference',np.round(np.mean(np.abs(np.subtract(real['all_pfr'],ind['all_pfr']))),5))
    return dict(variant=label,n=n,seed=seed,same_words=float(np.mean(y[valid]==target[valid])),same_trial=float((y==target).all(2).mean()),
        source=real,impl=ind,alternative_random_generator=alt)
def check():
    v=[refcheck('printed','printed',1469,61013),refcheck('square','square',1469,64013),refcheck('literal','fit',384,60061)]
    (R/'cmr_refcheck.json').write_text(json.dumps(v,indent=1))
def experiment(key,reps,workers=5):
    n=1469;start=time.monotonic();ids=np.arange(n)
    out=C/('cmr_'+key+'.npy')
    result=np.lib.format.open_memmap(out,dtype='int16',mode='w+',shape=(reps,n,16,30))
    for batch in range(reps):
        seeds=np.asarray(6126701+batch*65537+ids,dtype='uint64')
        result[batch]=project(key,ids,seeds,workers=workers)
        if batch%4==0 or batch==reps-1:print(key,batch+1,round(time.monotonic()-start,2),'s',flush=True)
    result.flush()
    c=[]
    for run in result:c.append(baseline_curve(run,ids))
    target=json.loads((C/'cmr_center.json').read_bytes())
    q=[]
    for field in ['all_spc','all_pfr','matched_spc','matched_pfr']:
        if key=='mixed'and field.startswith('all'):continue
        arr=np.asarray([d[field]for d in c])
        mu=arr.mean(0);se=arr.std(0,ddof=1)/np.sqrt(reps) if reps>1 else np.full(arr.shape[1],np.nan);k=field.split('_')[1]
        for j,m in enumerate(mu):
            q.append(dict(config=key,runs=reps,metric=field,position=j+1,value=m,mcse=se[j],archive=target['center'][k][j],behavior=target['published_targets'][k][j]))
        print(key,field,'overall',round(mu.sum()/12 if k=='spc'else mu.sum(),4),'MAE vs grid, MAE vs behavior',np.round([np.mean(abs(mu-target[ref][k]))for ref in ['center','published_targets']],4),flush=True)
    pd.DataFrame(q).to_csv(R/('calibration_'+key+'.csv'),index=False)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='check':check()
 else:
    items=sys.argv[1:]or ['printed:32','square:12','literal:6','mixed:12','modality:12','gaussian:12']
    for arg in items:
        key,n=arg.split(':');experiment(key,int(n))
