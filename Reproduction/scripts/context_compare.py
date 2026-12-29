"""Compare contact, direction, and continuation on the identical real 12-word trials.
Weights use only study records. Standard errors treat the calibrated parameter vector as fixed."""
from context_diagnostics import *
from b1_entry import point,cluster
def cells(data,A,who,audio,metric='USF',window='full',balanced=True):
    X=data;n,L=X.shape
    sim=A[X[:,:-1],X[:,1:]]
    h=sim>.7 if metric=='USF' else sim>=.515
    w=sim<.14 if metric=='USF' else sim<=.188
    ok=h|w
    if window=='interior':ok[:,L-3:]=False
    if window in ('visual','auditory'):
        ok[audio[who]!=(window=='auditory')]=False
    row,i=np.nonzero(ok);high=h[row,i];a=X[row,i];b=X[row,i+1]
    pair=np.minimum(a,b).astype('int64')*1638+np.maximum(a,b)
    sign=a<b
    code=np.unique(pair,return_inverse=True)[1];N=np.bincount(code);F=np.bincount(code,weights=sign)
    rev=np.where(sign,N[code]-F[code],F[code])
    weight=rev/N[code] if balanced else np.ones(len(i))
    used=weight>0
    if balanced:
        np.testing.assert_allclose(np.bincount(code,weights=weight*(2.*sign-1)),0,atol=1e-10)
    return row[used],i[used],high[used],weight[used],pair[used]
def variables(y,cell):
    r,i,h,w,pair=cell
    rank=np.where(y>0,y,9999)
    order=rank.argsort(1);pos=order.argsort(1)
    a=rank[r,i];b=rank[r,i+1]
    earlier=(a<b);later=(b<a);reach=earlier|later
    u=np.minimum(pos[r,i],pos[r,i+1])
    prev=order[r,np.maximum(u-1,0)]
    enter=reach&(u>0)&(rank[r,prev]+1==np.minimum(a,b))
    both=(a<9999)&(b<9999);joined=both&(abs(pos[r,i]-pos[r,i+1])==1)
    after=enter&(prev>i+1);before=enter&(prev<i)
    assert (after.sum()+before.sum())==enter.sum()
    return np.vstack([reach,earlier,enter,enter&earlier,after,after&earlier,before,before&earlier,both,joined,
        joined&earlier,joined&later,(reach&~both)&earlier,(reach&~both)&later]).astype('int8')
def summaries(arr,cell,who):
    row,i,high,w,pair=cell
    one=np.ones(len(i))
    vals={'reach':(arr[0],one),'earlier_if_reached':(arr[1],arr[0]),'uninterrupted':(arr[3],arr[2]),'from_later':(arr[5],arr[4]),
          'from_earlier':(arr[7],arr[6]),'both':(arr[8],one),'successive':(arr[9],one),
          'net':(2.*arr[1]-arr[0],one),'net_successive':(arr[10]-arr[11],one),'net_one':(arr[12]-arr[13],one),
          'forward_completion':(arr[10],arr[1]),'reverse_completion':(arr[11],arr[0]-arr[1])}
    output={}
    for key,(y,d)in vals.items():
        q=[]
        for use in [high,~high]:
            denom=w[use]@d[use];estimate=w[use]@y[use]/denom
            error=w*use*(y-estimate*d)/denom
            q.append([estimate,error,float(d[use].sum())])
        output[key]=(q[0][0],q[1][0],q[0][0]-q[1][0],q[0][1]-q[1][1],q[0][2],q[1][2])
    return output
def compare(x,X,obs,who,config,predictions,A,metric='USF',window='full',balanced=True):
    cell=cells(X,A,who,x['audio'],metric,window,balanced)
    people=who[cell[0]];pairs=cell[-1]
    a=variables(obs,cell);b=np.asarray([variables(y,cell)for y in predictions],dtype='int8')
    ha=summaries(a,cell,who);hb=summaries(b.mean(0),cell,who)
    # Per-draw estimates are for simulation precision only. The reported estimate
    # substitutes per-trial expected numerators and denominators and takes their ratio.
    runs=[]
    for values in b:
        f,g=values[1],values[0];w=cell[3];h=cell[2]
        runs.append((w[h]@f[h])/(w[h]@g[h])-(w[~h]@f[~h])/(w[~h]@g[~h]))
    mcse=np.std(runs,ddof=1)/(len(runs)**.5)
    out=[]
    for k in ha:
        v=ha[k];u=hb[k]
        def calculation(estimate,score,g=people):
            return point(estimate,cluster(score,g))
        hse=calculation(v[2],v[3]);mse=calculation(u[2],u[3])
        gap=calculation(v[2]-u[2],v[3]-u[3])
        lexical=calculation(v[2]-u[2],v[3]-u[3],pairs)
        out.append(dict(config=config,metric=metric,window=window,balanced=balanced,outcome=k,
           high_count=v[4],weak_count=v[5],sim_high_count=u[4],sim_weak_count=u[5],
           observed_strong=v[0],observed_weak=v[1],sim_strong=u[0],sim_weak=u[1],
           observed=v[2],observed_lo=hse['lo'],observed_hi=hse['hi'],predicted=u[2],sim_lo=mse['lo'],sim_hi=mse['hi'],
           lex_lo=lexical['lo'],lex_hi=lexical['hi'],mcse=mcse if k=='earlier_if_reached'else np.nan,**gap))
    return out
def main():
    x,X,y,pid=matched()
    A=np.load(C/'ext_metrics.npz')['assoc']
    W=np.zeros_like(A);ix=x['words'];W[ix[:,None],ix]=x['matrix']
    out=[]
    for key in CONFIG:
        sam=list(paths(x,key))
        out+=compare(x,X,y,pid,key,sam,A)
        if key=='printed':
            for window in ('visual','auditory','interior'):
                out+=compare(x,X,y,pid,key,sam,A,window=window)
            out+=compare(x,X,y,pid,key,sam,A,balanced=False)
            out+=compare(x,X,y,pid,key,sam,W,metric='W2V')
        print(key,'ok',flush=True)
    q=pd.DataFrame(out)
    q.to_csv(R/'context_entry.csv',index=False)
    print(q[q.outcome=='earlier_if_reached'][['config','metric','window','balanced','high_count','weak_count','observed','predicted','est','lo','hi','mcse']].round(4).to_string(index=False))
if __name__=='__main__':main()
