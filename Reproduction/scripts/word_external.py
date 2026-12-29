"""Score list-specific recalls in the disjoint short-list task. No final recall or recognition responses."""
from word_data import *
def extract_ext():
 z,fl,cases=base()
 files=[f for f in names(z,'ltpFR') if ids(f)[0]not in set(cases)and ids(f)[1]<=14]
 names0=sorted(set(ids(f)[0]for f in files))
 lookup={(names0.index(ids(n)[0]),ids(n)[1]):n for n in files}
 s=pd.read_pickle(C/'ext_layout.pkl').sort_values(['person','session','L']).reset_index(drop=True)
 # require complete sessions, and remove the first two (non-balanced orientation lists) of Experiment 2
 sz=s.groupby(['person','session']).L.transform('size')
 s=s[(s.num==sz)&((s.exp==1)|(s.L>2))].reset_index(drop=True)
 tokens,_,_,_=norms(True)
 X=np.array([[tokens[k]for k in w]for w in s.words],dtype=np.int32)
 ranks=np.zeros(X.shape,np.int16);tau=np.full(X.shape,np.nan);counts=Counter()
 task=np.array([[float(x) if x not in ('n/a','') else -2 for x in t]for t in s.tasks])
 for (person,sess),g in s.groupby(['person','session']):
    tr,h=hdr(z,lookup[person,sess])
    ix={int(v.L):v.Index for v in g.itertuples()};words={r.Index:{w:i for i,w in enumerate(r.words)}for r in g.itertuples()}
    tests=g.set_index('L').rectime.to_dict()
    raw=defaultdict(list);nums=defaultdict(dict)
    for f in tr:
        typ=f[h['trial_type']];trial=f[h['trial']]
        if typ not in ['WORD','REC_WORD']or trial=='n/a':continue
        t=int(float(trial))
        if t not in ix:continue
        w=f[h['item_name']].strip().upper()
        code=f[h['item_num']];tt=float(f[h['onset']])-tests[t]
        if typ=='WORD':nums[t][w]=code;continue
        if not (-.3<=tt<80):counts['outside_recall']+=1;continue
        raw[t].append((tt,w,code))
    for t,k in ix.items():
        assert len(nums[t])==16
        for rank,(tt,w,num)in enumerate(sorted(raw[t]),1):
            counts['reported']+=1
            if w not in words[k]:counts['intrusions']+=1;continue
            j=words[k][w]
            if num!=nums[t][w]:counts['code_disagreement']+=1
            if ranks[k,j]>0:counts['repeat']+=1;continue
            ranks[k,j]=rank;tau[k,j]=tt;counts['unique_correct']+=1
 print('overall',dict(counts),flush=True)
 info=[]
 for label,mask in [('ext1',s.exp==1),('ext2',s.exp==2)]:
    g=s[mask]
    pack=dict(X=X[mask],rank=ranks[mask],clock=tau[mask],task=task[mask],person=pd.factorize(g.person)[0].astype('int32'),
       session=g.session.to_numpy(),L=g.L.to_numpy(),goodclock=np.ones(len(g),dtype=bool),pre=g.between.to_numpy(),end=g.end.to_numpy(),
       actualISI=g.isi.to_numpy(),retention=g.retention.to_numpy())
    np.savez_compressed(C/('trials_'+label+'.npz'),**pack)
    info.append(dict(phase=label,people=g.person.nunique(),wordslots=len(g)*16,lists=len(g),sessions=g.groupby(['person','session']).ngroups,empty=int((pack['rank'].sum(1)==0).sum()),recalled=int((pack['rank']>0).sum())))
 print(info,flush=True)
 (R/'pair_flow_external.json').write_text(json.dumps(dict(flow=info,records=dict(counts)),indent=1),encoding='utf8')
if __name__=='__main__':extract_ext()
