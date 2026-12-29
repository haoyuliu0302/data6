"""Parse only the requested split's immediate list tests in the delayed free recall task."""
from word_layout import *
import sys
def recs(z,n):
 tr,h=hdr(z,n)
 take=[h[k]for k in ['trial_type','trial','onset','item_name','item_num']]
 lists=defaultdict(list);said=defaultdict(list);ticks={};counter=Counter()
 for r in tr:
    if r[take[0]]not in ('WORD','REC_WORD','REC_START'):continue
    typ,i,ts,w,number=[r[j]for j in take]
    if i=='n/a':counter['missing_list']+=1;continue
    i=int(float(i));ts=float(ts);w=w.strip().upper()
    if typ=='WORD':lists[i].append((w,number))
    if typ=='REC_WORD':said[i].append((ts,w,number))
    if typ=='REC_START':ticks[i]=ts
 ranks=[];clocks=[];tokens=[]
 for i in range(1,len(lists)+1):
    mat=lists[i]
    cmap={w:j for j,(w,idx)in enumerate(mat)}
    assert len(mat)==len(cmap)
    rank=np.zeros(len(mat),int);clock=np.full(len(mat),np.nan)
    for j,(ts,w,idx)in enumerate(sorted(said[i]),1):
        counter['reported']+=1
        if w not in cmap:
            counter['intrusions']+=1;continue
        pos=cmap[w]
        if ts<ticks[i] or ts-ticks[i]>95:counter['odd_clock']+=1
        if idx!=mat[pos][1]:counter['code_disagreement']+=1
        if rank[pos]:
            counter['repeat']+=1;continue
        rank[pos]=j;clock[pos]=ts-ticks[i];counter['unique_correct']+=1
    tokens.append([w for w,idx in mat]);ranks.append(rank);clocks.append(clock)
 return np.array(ranks),np.array(clocks),tokens,counter
def load_phase(phase):
 s=layout_for(phase)
 z,files,cases=base()
 lookup={ids(n):n for n in files}
 X=presentation(s)
 ranks=np.zeros(X.shape,np.int16);tau=np.full(X.shape,np.nan)
 counts=Counter()
 for (p,j),sub in s.groupby(['person','session']):
    r,t,w,c=recs(z,lookup[cases[p],j]);counts.update(c)
    assert (r.shape==(24,24))and (w==list(sub.words))
    ranks[sub.index]=r;tau[sub.index]=t
 assert counts['unique_correct']==int((ranks>0).sum())
 print(phase,len(s),dict(counts),'empty',sum(ranks.sum(1)==0),flush=True)
 pack=dict(X=X,rank=ranks,clock=tau,person=pd.factorize(s.person)[0].astype('int32'),session=s.session.values,L=s.L.values,
           goodclock=s.retention.between(20,35).values,pre=s.pre.values,retention=s.retention.values)
 np.savez_compressed(C/('trials_'+phase+'.npz'),**pack)
 info=dict(phase=phase,nlists=len(s),sessions=len(s)//24,people=s.person.nunique(),empty=int(sum(ranks.sum(1)==0)),presented=int(X.size),**counts)
 (R/('pair_flow_'+phase+'.json')).write_text(json.dumps(info,indent=1),encoding='utf8')
 return pack
def quick(phase):
 f=np.load(C/('trials_'+phase+'.npz'),allow_pickle=False)
 return {k:f[k]for k in f.files}
def raw(phase):
 p=quick(phase);x=p['X'];rank=p['rank']
 ids,A,G,D0=norms()
 i,j=np.triu_indices(x.shape[1],1);blocks=[]
 for title,want in [('adj',j-i==1),('lag2',j-i==2),('lag35',(j-i>=3)&(j-i<=5)),('far',j-i>=6)]:
    q,w=i[want],j[want]
    a=A[x[:,q],x[:,w]]
    for typ,cond in [('high',a>.7),('low',a<.14)]:
        r=rank[:,q][cond];s=rank[:,w][cond]
        K=(r>0).astype(int)+(s>0)
        h=(K==2);one=(K==1)
        blocks.append(dict(tag=typ,lag=title,n=len(K),any=np.mean(K>0),both=np.mean(h),one=np.mean(one),none=np.mean(K==0),M=K.mean()/2,
                     seq=np.mean(abs(r[h]-s[h])==1),init=np.mean((r==1)|(s==1)),lt=np.mean(r>0),rt=np.mean(s>0)))
 out=pd.DataFrame(blocks);out.to_csv(R/('pair_raw_'+phase+'.csv'),index=False)
 print(out.round(4).to_string(index=False))
if __name__=='__main__':
 if len(sys.argv)!=2 or sys.argv[1]not in ('development','validation'):raise SystemExit('Specify split')
 phase=sys.argv[1];load_phase(phase);raw(phase)
