"""Use only authors' pre-scored serial positions. Verify against the independent scoring flag."""
from paz_design import *
def extract():
    z=zipfile.ZipFile(S/'paz.zip');prefix=z.namelist()[0]
    d=pd.read_csv(z.open(prefix+'Data/recall_data.csv'),usecols=['subject','experiment','wrote_notes','list_num','modality','list_length','pres_rate'])
    d=d[d.wrote_notes.eq(0)].sort_values(['subject','list_num']).reset_index(drop=True)
    layout=dict(np.load(C/'paz_layout.npz'));X=layout['X'];lens=layout['length']
    assert np.array_equal(layout['person'],pd.factorize(d.subject,sort=False)[0])
    assert np.array_equal(d.list_length,lens) and np.array_equal(d.list_num,layout['list'])
    rank=np.zeros_like(X,dtype='int16')
    counts=dict(checked=0,discrepancies=0,zero_before_valid=0,repetitions=0,prior_or_other=0)
    counts.update(tokens=0,confirmed_unique_hits=0,only_later=0,only_later_test=0,priors=0)
    for idx,id0 in enumerate(d.subject.unique()):
        u=json.loads(z.read(prefix+'Data/data/'+str(id0)+'.json'))
        studied={str(word).strip().upper():(j,k) for j,items in enumerate(u['pres_words']) for k,word in enumerate(items[:int(u['list_len'][j])])}
        assert len(studied)==324
        now=set();later=set()
        flags={(j,k)for j,vv in enumerate(u['recalled']) for k,v in enumerate(vv) if v==1}
        for j,r in enumerate(u['serialpos']):
            row=idx*18+j;L=lens[row]
            assert len(u['serialpos'])==18 and int(u['list_len'][j])==L
            assert (u['pres_mod'][j]=='a')==layout['audio'][row]
            assert int(u['pres_rate'][j])==layout['pace'][row]
            cnt=0;end=False
            for num,item in enumerate(r):
                if item==0 or pd.isna(item):
                    end=True;continue
                if end:counts['zero_before_valid']+=1
                cnt+=1
                w=str(u['rec_words'][j][num]).strip().upper()
                if item<0:
                    counts['prior_or_other']+=1
                    if item>-999:
                        counts['priors']+=1
                        assert w in studied and studied[w][0]==j+item
                        later.add(studied[w])
                    continue
                assert studied[w]==(j,item-1)
                now.add(studied[w]);counts['tokens']+=1
                k=int(item)-1;assert 0<=k<L
                if rank[row,k]==0:rank[row,k]=cnt
                else:counts['repetitions']+=1
            flag=np.asarray(u['recalled'][j],float)[:L]
            counts['discrepancies']+=int(((rank[row,:L]>0)!=(flag>0)).sum())
            counts['checked']+=L.item()
        assert flags==now|later
        counts['confirmed_unique_hits']+=len(now)
        counts['only_later']+=len(later-now)
        counts['only_later_test']+=sum(j>=2 for j,k in (later-now))
    assert counts['discrepancies']==counts['only_later']
    assert int((rank>0).sum())==counts['confirmed_unique_hits']
    assert not counts['zero_before_valid']
    counts['test_people']=len(np.unique(layout['person']))
    counts['test_lists']=int((lens!=18).sum())
    counts['practice_lists']=int((lens==18).sum())
    counts['test_pool']=int(len(np.unique(X[X>=0])))
    counts['max_repeat_study_words']=int(max(324-np.unique(v[v>=0]).size for v in X.reshape(-1,18*24)))
    print('archive checks',counts)
    np.savez_compressed(C/'paz_scored.npz',**layout,rank=rank)
    (R/'paz_flow.json').write_text(json.dumps(counts,indent=1),encoding='utf8')
if __name__=='__main__':extract()
