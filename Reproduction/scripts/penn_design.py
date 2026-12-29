"""Read the public PEERS trial structure, not the recall outcomes. Runs inside one CPU."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,zipfile,io,re,hashlib,json
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1];D=P/'sources';R=P/'results';C=P/'local_penn'
def names(z,task='ltpFR2'):
 return sorted([n for n in z.namelist()if n.endswith('_task-'+task+'_events.tsv')])
def ids(n):
 p=n.split('/')
 return p[1],int(p[2].split('-')[-1])
def hdr(z,n):
 f=io.TextIOWrapper(z.open(n),encoding='utf8')
 tr=csv.reader(f,delimiter='\t')
 head=next(tr)
 return tr,{k:i for i,k in enumerate(head)}
def layout(z,n):
 tr,h=hdr(z,n)
 tt=h['trial_type'];tl=h['trial'];on=h['onset'];st=h['item_name']
 out=[];dists=defaultdict(list);rec={};seq=defaultdict(list);rests=[]
 for r in tr:
    typ=r[tt]
    if typ not in {'WORD','DISTRACTOR','REC_START','REST_REWET'}:continue
    try:o=float(r[on])
    except ValueError:continue
    if typ=='REST_REWET':rests.append(o);continue
    if r[tl]=='n/a':continue
    i=int(float(r[tl]))
    if typ=='WORD':seq[i].append((o,r[st].strip().upper()))
    if typ=='DISTRACTOR':dists[i].append(o)
    if typ=='REC_START':rec[i]=o
 for i in sorted(seq):
    v=seq[i];a0=v[0][0];v1=v[-1][0];r1=rec.get(i,np.nan)
    pre=[x for x in dists[i]if x<a0]
    post=[x for x in dists[i]if v1<x<r1]
    gap=a0-rec.get(i-1,np.nan)
    rest=sum(rec.get(i-1,-np.inf)<o<a0 for o in rests)
    out.append(dict(L=i,words=[e for _,e in v],pre=len(pre),post=len(post),gap=gap,retention=r1-v1,interruption=rest))
 return out
def design():
 C.mkdir(exist_ok=True)
 z=zipfile.ZipFile(D/'peersBehavior.zip')
 files=names(z);cases=sorted({ids(n)[0]for n in files})
 earlier=set(ids(n)[0]for n in names(z,'ltpFR'))
 print('people',len(cases),'overlap',len(earlier&set(cases)),'in earlier only',len(earlier-set(cases)),flush=True)
 blocks=[];missing=0;sets=Counter();pools={}
 for n in files:
    u,s=ids(n);arr=layout(z,n);ok=len(arr)==24 and all(o['L']==j+1 and len(o['words'])==24 for j,o in enumerate(arr))
    w=tuple(sorted(w for b in arr for w in b['words']))
    good=ok and len(set(w))==576
    if not good:missing+=1
    if good:sets[w]+=1
    pools[cases.index(u),s]=w
    for l in arr:blocks.append(dict(person=cases.index(u),session=s,whole=good,**l))
 d=pd.DataFrame(blocks)
 common=sets.most_common(1)[0][0]
 d['usual']=[pools[x]==common for x in zip(d.person,d.session)]
 d.to_pickle(C/'layout.pkl')
 (R/'penn_words.txt').write_text('\n'.join(common)+'\n',encoding='utf8')
 a=d.groupby(['person','session']).agg(L=('L','size'),whole=('whole','first'),usual=('usual','first'),pre=('pre','sum'),post=('post','sum'),rests=('interruption','sum')).reset_index()
 summary=dict(archive_count=len(files),people=len(cases),people_overlap=len(earlier&set(cases)),earlier_only=len(earlier-set(cases)),usable_archive_layout=int(a.whole.sum()),bad_archive=len(files)-int(a.whole.sum()),bad_layout=missing,modal_pool=int(a.usual.sum()),n_modes=len(sets))
 print(summary,flush=True)
 print(a.groupby('session').agg(n=('person','size'),usual=('usual','sum'),whole=('whole','sum')).iloc[[0,1,-3,-2,-1]].to_string())
 v=d[d.usual]
 print(v.groupby('pre').gap.describe().round(2).to_string())
 print('assignment per session',a[a.usual].pre.value_counts().to_dict(),'post',a[a.usual].post.value_counts().to_dict())
 print('num words and assignment',v.pre.value_counts().to_dict())
 print('rest share',v.groupby('L').interruption.mean().round(2).to_list())
 print('assignment share',v.groupby('L').pre.mean().round(3).to_list())
 print('common list orders',v.words.map(tuple).nunique(),len(v))
 (R/'penn_layout.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
 a.groupby('session').agg(n=('person','size'),usual=('usual','sum'),whole=('whole','sum')).to_csv(R/'penn_sessions.csv')
 v.groupby('L').agg(n=('person','size'),pre=('pre','mean'),post=('post','mean'),rest=('interruption','mean'),gap=('gap','median'),retention=('retention','median')).to_csv(R/'penn_timing.csv')
if __name__=='__main__':design()
