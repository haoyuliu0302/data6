"""Does the excess association depend on an interpolated task? Equal final delays.
Use the SAME global pair support across the four cells. Participant-clustered influence contrasts."""
from word_pair import *
def conditions(phase='ext2'):
 d=quick(phase)
 use=np.flatnonzero(d['end']>0)
 d={k:v[use]for k,v in d.items()}
 d['person']=pd.factorize(d['person'])[0]
 if not (C/'quota_ext2.npz').exists():generate('ext2')
 q0=np.load(C/'quota_ext2.npz')
 p=q0['p'][use];q=q0['q'][use]
 rank=d['rank'];who=d['person'];n=who.max()+1
 typ=(d['pre']>0).astype(int)+2*(d['end']==16).astype(int)
 assert np.all(np.isin(d['pre'],[0,8,16])) and np.all((d['pre']==0)|(d['pre']==d['end']))
 r,i,j,z,h=makepairs(d,norms(True)[1],.7,external=True)
 adj=j-i==1
 groups=h.astype(int)*2+adj
 a=(rank[r,i]>0).astype(float);b=(rank[r,j]>0).astype(float);both=a*b
 pa=p[r,i];pb=p[r,j];pab=q[r,i,j]
 keep=typ[r];person=who[r]
 tab={};cells=[]
 for k in range(4):
    take=keep==k
    tmp={}
    cr,diffs=cell_effects(groups[take],a[take],b[take],(both[take],pab[take],pa[take],pb[take]),person[take],tmp,phase,['0-8','8-8','0-16','16-16'][k])
    cells.extend(cr)
    for mode in ('raw','quota','over_quota'):
        for outcome in ['theta','both','any','M']:
            f=dict(raw=1,quota=-1)if mode=='over_quota'else {mode:1.}
            v=0.;psi=np.zeros(n)
            for ref,mult in f.items():
                for g,sign in enumerate([1,-1,-1,1]):
                    y,s=tmp[ref,g,outcome];v+=mult*sign*y;psi[:len(s)]+=mult*sign*s
            tab[k,mode,outcome]=v,psi
 estimates=[]
 def add(contrast,point,inf):
    se=np.sqrt(inf@inf*n/(n-1.))
    estimates.append(dict(scope=mode,metric=outcome,contrast=contrast,**coef_record(point,se,n),
       lo90=point-tdist.ppf(.95,n-1)*se,hi90=point+tdist.ppf(.95,n-1)*se))
 for mode in ('raw','quota','over_quota'):
    for outcome in ['theta','both','any','M']:
        v=np.array([tab[k,mode,outcome][0]for k in range(4)])
        s=np.stack([tab[k,mode,outcome][1]for k in range(4)])
        for label,w in [('0-8',[1,0,0,0]),('8-8',[0,1,0,0]),('0-16',[0,0,1,0]),('16-16',[0,0,0,1]),('short_delay_change',[-1,1,0,0]),('long_delay_change',[0,0,-1,1]),('uninterrupted',[.5,0,.5,0]),('interrupted',[0,.5,0,.5]),('change',[-.5,.5,-.5,.5])]:
            add(label,np.dot(w,v),np.array(w)@s)
        x0=(v[0]+v[2])/2;x1=(v[1]+v[3])/2;g0=(s[0]+s[2])/2;g1=(s[1]+s[3])/2
        for limit in [.5,.6]:
            add('above_'+str(limit),x1-limit*x0,g1-limit*g0)
        if x0!=0:add('ratio_delta',x1/x0,g1/x0-g0*x1/x0**2)
 a0=pd.DataFrame(estimates);a0.to_csv(R/'pair_delay.csv',index=False)
 pd.DataFrame(cells).to_csv(R/'pair_delay_cells.csv',index=False)
 print(a0[(a0.scope=='over_quota')&(a0.metric=='theta')][['contrast','est','lo','hi','p','lo90','hi90']].round(5).to_string(index=False))
if __name__=='__main__':conditions()
