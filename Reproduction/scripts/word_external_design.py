"""No recall contents. Resolve distinct archive identifiers and the timing of lists in ltpFR."""
from word_layout import *
def outline():
 z,unused,cases=base();exclude=set(cases)
 files=[f for f in names(z,'ltpFR') if ids(f)[0]not in exclude and ids(f)[1]<=14]
 names0=sorted(set(ids(f)[0]for f in files))
 rows=[];dropped=Counter()
 for path in sorted(files):
    sid,j=ids(path)
    tr,h=hdr(z,path);words=defaultdict(list);starts=defaultdict(list)
    for r in tr:
        tp=r[h['trial_type']]
        if tp not in ('WORD','REC_START')or r[h['trial']]=='n/a':continue
        i=int(float(r[h['trial']]));o=float(r[h['onset']])
        if tp=='WORD':words[i].append((r[h['item_name']].upper().strip(),o,r[h['task']]))
        elif tp=='REC_START':starts[i].append(o)
    study=1 if j<7 else 2
    if (study==1 and len(words)!=16)or(study==2 and len(words)not in (12,14)):
        dropped[study,len(words)]+=1;continue
    for i,w in words.items():
        if len(w)!=16 or len({r[0]for r in w})!=16:
            dropped['length']+=1;continue
        recl=[o for o in starts[i] if 0<o-w[-1][1]<35]
        if len(recl)!=1:dropped['starts']+=1;continue
        dt=np.median(np.diff([r[1]for r in w]));test=recl[0];t=test-w[-1][1]
        bt=0 if dt<8 else 8 if dt<16 else 16
        end=0 if t<9.5 else 8 if t<17 else 16
        if (study==1 and (bt or end))or (bt,end) not in [(0,0),(0,8),(0,16),(8,8),(16,16)]:
            dropped['delay']+=1;continue
        rows.append(dict(person=names0.index(sid),session=j,L=i,wordtime=w[0][1],rectime=test,exp=study,
                num=len(words),words=[b[0]for b in w],tasks=[b[2]for b in w],isi=dt,retention=t,between=bt,end=end))
 t=pd.DataFrame(rows)
 t.to_pickle(C/'ext_layout.pkl')
 t.groupby(['exp','session','between','end']).agg(lists=('person','size'),people=('person','nunique'),med=('isi','median'),ret=('retention','median')).to_csv(R/'penn_external_structure.csv')
 print('dropped',dropped,'words',len(set(t.explode('words').words)))
 print(t.groupby(['exp','between','end']).agg(n=('person','size'),nsub=('person','nunique'),med=('isi','median'),ret=('retention','median')).round(2))
 print(t[t.exp==2].groupby(['session','L']).between.mean().unstack().iloc[:2].round(1))
 return t
if __name__=='__main__':outline()
