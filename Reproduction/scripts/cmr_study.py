"""Pazdera & Kahana, Simulation 1 stimulus construction and calibration checks.
Only numerical data and literal settings are read. Never deserialize arbitrary
code from the archive. The grid is inspected as a stream of primitive bytes."""
import numpy as np,pandas as pd,hashlib,json,ast,zipfile,pickletools,io
from pathlib import Path
from new_data import C,S,P,R
PAR=['beta_enc','beta_rec','gamma_fc','gamma_cf','phi_s','phi_d','kappa','eta','s_cf','beta_rec_post','omega','alpha','c_thresh','lamb']
def center_stats(data,params):
    row=[];seq=0
    for op,arg,offset in pickletools.genops(data):
        if op.name=='BINUNICODE' and len(arg)==96:
            row.append(np.frombuffer(arg.encode('latin1'),'<f8'))
        if op.name=='BINUNICODE'and len(arg)==112:
            theta=np.frombuffer(arg.encode('latin1'),'<f8')
            assert len(row)==8
            if np.allclose(theta,params,atol=1e-12,rtol=0):
                assert seq==5100
                return {k:list(map(float,v))for k,v in zip(['spc','spc_se','spc_fr1','spc_fr1_se','spc_frl4','spc_frl4_se','pfr','pfr_se'],row)}
            row=[];seq+=1
    raise ValueError('no reference center')
def prepare():
    z=zipfile.ZipFile(S/'paz.zip');root=z.namelist()[0]
    raw=z.read(root+'Modeling/CMR2/CMR2_pack_cyth.pyx')
    assert hashlib.sha256(raw).hexdigest()=='3d9c8e7f06a1bd8fb70c6ce9c67a873d2985b6e0863294dfdd0ecd932e57e6b2'
    txt=json.loads(z.read(root+'Modeling/Simulations/sim2a.ipynb'))
    w=''.join(''.join(q['source'])for q in txt['cells'] if q['cell_type']=='code')
    s=w.split('params = [',1)[1].split(']',1)[0]
    params=np.array(ast.literal_eval('['+s+']'),float)
    assert params.shape==(14,)
    center=center_stats(z.open(root+'Modeling/CMR2/sim2a_results.pkl'),params)
    target=json.loads(z.read(root+'Modeling/CMR2/target_stats_sim1a.json'))
    lex=np.load(C/'ext_metrics.npz')['words']
    wp=z.read(root+'Modeling/CMR2/wasnorm_wordpool.txt').decode('utf8').splitlines()
    np.testing.assert_array_equal(lex,wp)
    assert np.all(lex==np.sort(lex))
    W=np.loadtxt(z.open(root+'Modeling/CMR2/w2v.txt')).astype('float32')
    assert W.shape==(len(lex),len(lex))and np.isfinite(W).all()
    a=np.load(C/'paz_scored.npz');sel=(a['exp']==2)&(a['length']!=18)
    who=a['person'][sel];unique,index=np.unique(who,return_inverse=True)
    X=a['X'][sel].reshape(-1,16,24);Y=a['rank'][sel].reshape(-1,16,24)
    mask=a['length'][sel].reshape(-1,16)==12
    audio=a['audio'][sel].reshape(-1,16)
    assert len(X)==1469 and (mask.sum(1)==8).all()
    assert np.all(audio==audio[:,0,None])and (audio[:,0].sum()==734)
    assert np.all(X[:,:,:12]>=0)
    ids=np.unique(X[X>=0])
    short=np.full_like(X,-1);short[X>=0]=np.searchsorted(ids,X[X>=0])
    values={k:v['12'] for k,v in target.items()if isinstance(v,dict)and '12'in v}
    rawstats={'param_names':PAR,'fit101':params.tolist(),'center':center,'published_targets':values}
    (C/'cmr_center.json').write_text(json.dumps(rawstats,indent=2),encoding='utf8')
    np.savez_compressed(C/'cmr_input.npz',matrix=W[ids[:,None],ids],words=ids,order=short,actual12=mask,audio=audio[:,0])
    # First reports are literal first outputs, not first hits past any intrusion.
    spc=(Y[mask,:12]>0).mean(0);pfr=(Y[mask,:12]==1).mean(0)
    print('empirical vs calibration',max(abs(spc-values['spc'])),max(abs(pfr-values['pfr'])))
    for k in ('spc','pfr'):
        print(k,'target',np.round(values[k],3),'archived',np.round(center[k],3))
    print('W2V',len(ids),W.min(),W.max(),np.mean(np.abs(W-W.T)))
if __name__=='__main__':prepare()
