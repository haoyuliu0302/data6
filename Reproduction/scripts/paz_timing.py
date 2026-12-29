"""Extract the two inter-onset proxies from the study trials alone. Do not preserve original event streams."""
from paz_design import *
def prepare():
    z=zipfile.ZipFile(S/'paz.zip');p=z.namelist()[0]
    d=pd.read_csv(z.open(p+'Data/recall_data.csv'),usecols=['subject','wrote_notes','list_num'])
    d=d[d.wrote_notes==0].sort_values(['subject','list_num']).reset_index(drop=True)
    layout=dict(np.load(C/'paz_scored.npz'))
    assert np.array_equal(layout['person'],pd.factorize(d.subject,sort=False)[0])
    assert np.array_equal(d.list_num,layout['list'])
    done=np.full((len(d),24),np.nan);pool=np.load(C/'ext_metrics.npz')['words']
    for idx,zid in enumerate(d.subject.unique()):
        raw=json.loads(z.read(p+'Data/events/'+str(zid)+'.json'))['data']
        for ev in raw:
            t=ev['trialdata']
            if t.get('type') not in ['PRES_VIS','PRES_AUD']:continue
            row=idx*18+int(t['trial']);k=int(t['serialpos'])
            assert np.isnan(done[row,k])
            assert bool(layout['audio'][row])==(t['type']=='PRES_AUD')
            assert str(t['word']).strip().upper()==str(pool[layout['X'][row,k]]).upper()
            assert int(t['conditions'][1])==layout['pace'][row]
            done[row,k]=int(t['time_elapsed'])
    assert np.array_equal(np.isfinite(done).sum(1),layout['length'])
    h=layout['length'].astype(int)-1-layout['audio'].astype(int)
    pos=h[:,None]+np.array([-2,-1,0])
    ir=np.diff(np.take_along_axis(done,pos,axis=1),axis=1)
    proxy=ir-layout['pace'][:,None]
    assert np.isfinite(proxy).all()
    np.savez_compressed(C/'intervals.npz',ab=proxy[:,0].astype('int32'),bc=proxy[:,1].astype('int32'))
    print('verified',np.isfinite(done).sum(),'presentations',len(d),'trial endpoints')
    for mod in [False,True]:
        a=proxy[(layout['audio']==mod)&(layout['length']!=18)]
        print('auditory',mod,len(a),np.percentile(a,[0,1,50,99,100]),(a[:,0]==a[:,1]).sum(),((a<700)|(a>1400)).any(axis=1).sum())
if __name__=='__main__':prepare()
