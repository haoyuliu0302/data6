"""Extract only serial positions, order, study assignments, and inclusion masks. No raw strings are retained."""
from pathlib import Path
import hashlib,json,numpy as np,h5py
P=Path(__file__).resolve().parents[1];S=P/'sources';C=P/'local_penn';R=P/'results'
def first_rank(q,L=16):
    assert np.isfinite(q).all() and np.array_equal(q,q.astype(int))
    assert set(np.unique(q))<=set(range(-4,L))
    a=q.reshape(-1,q.shape[-1]).astype(int)
    ok=(a>=0);r,j=np.where(ok);b=np.full((len(a),L),9999,dtype='int16')
    np.minimum.at(b,(r,a[r,j]),j+1);b[b==9999]=0
    return b.reshape(q.shape[:-1]+(L,))
def words(name):
    q=(S/name).read_text(encoding='utf8').splitlines()
    assert np.array_equal(q,np.load(C/'ext_metrics.npz')['words'])
def main():
    words('mundwords.txt');words('mund26words.txt')
    w=np.loadtxt(S/'mundwas.csv',delimiter=',')
    assert np.isfinite(w).all() and w.shape==(1638,1638)
    np.savez_compressed(C/'author_was.npz',similarity=w.astype('float64'))
    with h5py.File(S/'mund.nc','r')as f:
        demo=(f['english_first_language'][:]==1)&(f['age'].asstr()[:]!='under 18')
        x=f['presented_item_ids'][:][demo];cond=f['trial_condition'][:][demo];a=f['recalls'][:][demo]
    assert (cond[:,:,None]==np.arange(1,4)).sum(1).min()==10
    correct=(a>=0).sum(2);valid=(correct>=2)&(correct<32)
    good=(correct<2).sum(1)<=3
    p=np.broadcast_to(np.arange(len(x))[:,None],x.shape[:2])
    keep=valid&good[:,None];rank=first_rank(a)
    assert np.array_equal((rank>0).sum(2)<=correct,np.ones_like(good[:,None]&valid))
    N,L=x.shape[0]*30,16
    assert len(np.unique(x.reshape(-1,L),axis=0))==N
    np.savez_compressed(C/'random_lists.npz',X=x.reshape(N,L).astype('int32'),rank=rank.reshape(N,L),
       condition=cond.ravel().astype('int8'),person=p.ravel().astype('int32'),included=keep.ravel(),
       visit=np.tile(np.arange(30),len(x)).astype('int8'))
    out={'source':825,'demographic_eligible':int(len(x)),'analyzed_people':int(good.sum()),
        'excluded_lists_among_retained':int((~valid[good]).sum()),'lists':int(keep.sum()),
        'exclusions_by_condition':[int(np.sum((~valid&good[:,None])&(cond==i)))for i in [1,2,3]],
        'nonnegative_repeats':int((correct-(rank>0).sum(2)).sum()),'reported_over_32':int(((a!=-1).sum(2)>32).sum()),
        'padding_gaps':int((((a==-1).cumsum(2)>0)&(a>=0)).sum())}
    print('2022',out,flush=True)
    with h5py.File(S/'mund26.nc','r')as f:
        x=f['presented_item_ids'][:].astype('int32');a=f['recalls'][:]
        ec=f['study_condition'][:];tc=f['test_condition'][:]
        ck=f['check3_acc'][:]
    assert np.isfinite(x).all()and set(ec)==set(tc)=={0.,1.}
    r=first_rank(a);assert r.shape==x.shape
    assert (np.diff(np.sort(x,axis=2),axis=2)>0).all()
    np.savez_compressed(C/'instruction.npz',X=x,rank=r,study=ec.astype('int8'),test=tc.astype('int8'),passed=ck>=1)
    out2=dict(source=len(x),passed=int(np.sum(ck>=1)),checks_including_missing=int(len(ck)-np.isfinite(ck).sum()),padding_gaps=int((((a==-1).cumsum(2)>0)&(a>=0)).sum()))
    print('switch',out2,flush=True)
    (R/'flow_new.json').write_text(json.dumps({'random':out,'switch':out2},indent=2),encoding='utf8')
if __name__=='__main__':main()
