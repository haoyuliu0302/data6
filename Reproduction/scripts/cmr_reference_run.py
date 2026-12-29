"""Run the archived Cython equations in isolation. Use for an independent implementation check."""
import os,sys
for key in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import numpy as np,json,time
root=Path(__file__).resolve().parents[1]
C=root/'local_penn';D=root/'verify/cmr_reference'
sys.path.insert(0,str(D))
import paz_reference as lib
def run(people=12,seed=611,mode='fit',mixed=False,workers=1):
 x=np.load(C/'cmr_input.npz');idx=np.unique(np.linspace(0,len(x['order'])-1,num=people).astype(int))
 inputs=x['order'][idx,:,:24 if mixed else 12]+1
 matrix=x['matrix'];par=json.loads((C/'cmr_center.json').read_bytes())
 params=lib.make_params(source_coding=False)
 params.update(dict(zip(par['param_names'],par['fit101'])))
 params.update(dt=250.,rec_time_limit=60000.,nitems_in_accumulator=48,max_recalls=30,learn_while_retrieving=False)
 if mode=='table':params['eta']=.007
 if mode.startswith('printed'):
    params.update(dict(zip(par['param_names'],[.439,.206,.165,.533,2.515,.536,.069,.007,1.912,.691,7.682,.842,.022,.063])))
 if mode=='square':params['eta']=params['eta']**2
 print('inputs',inputs.shape,matrix.shape,'model settings',params['eta'],flush=True)
 out=np.zeros((len(idx),16,30),dtype='int16')
 starts=time.monotonic()
 for ix,(key,X)in enumerate(zip(idx,inputs)):
    lib.set_noise_seed(seed+int(key))
    t=lib.CMR2(params,X,matrix,mode='IFR')
    for row in range(16):
        t.run_trial()
        z=np.asarray(t.rec_items[row],dtype='int16')
        out[ix,row,:len(z)]=z
    if ix<2 or (ix+1)%100==0:print(ix+1,round(time.monotonic()-starts,2),'sec',flush=True)
 print('time per session', (time.monotonic()-starts)/len(idx))
 ret=np.any((inputs[:,:,:,None]==out[:,:,None,:])&(inputs[:,:,:,None]>0),axis=-1)
 print('p',ret.mean(),'spc',np.round(ret.mean((0,1)),3))
 np.savez(D/('reference_'+mode+'_'+str(people)+'_'+str(seed)+'.npz'),ordered=idx,result=out)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
