"""Reanalyze deidentified records, rebuild tables, and compare every scoped value with the reference.
Usage: python -B run.py --verify | --quick | --full [--raw DIRECTORY] [--out NEW_DIRECTORY]"""
from pathlib import Path
import os,sys,subprocess,hashlib,shutil,json,datetime,argparse,time
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONHASHSEED']='0';os.environ['PYTHONUTF8']='1'
import numpy as np,pandas as pd
SRC=Path(__file__).resolve().parent
def ensure_ext_metrics():
    dst=SRC/'inputs'/'ext_metrics.npz'
    p1,p2=SRC/'inputs'/'ext_metrics.npz.part1',SRC/'inputs'/'ext_metrics.npz.part2'
    if not dst.exists() and p1.exists() and p2.exists():
        dst.write_bytes(p1.read_bytes()+p2.read_bytes())
def sha(f):
    with f.open('rb')as st:return hashlib.file_digest(st,'sha256').hexdigest()
def equal_raw(q,r):
    if q.suffix=='.npz':
        a=np.load(q);b=np.load(r)
        assert set(a.files)==set(b.files),q.name
        for k in a.files:
            if a[k].dtype.kind in 'US':np.testing.assert_array_equal(a[k],b[k])
            else:np.testing.assert_allclose(a[k],b[k],rtol=1.e-7,atol=1.e-8,equal_nan=True)
    elif q.suffix=='.npy':np.testing.assert_array_equal(np.load(q),np.load(r))
    elif q.suffix=='.json':assert json.loads(q.read_bytes())==json.loads(r.read_bytes()),q
def compare(dst,full,raw):
    ref=SRC/'reference';out=dst/'results';records=[];bad=[];skip=[]
    quick=['move_profile','move_match','move_support','move_adjusted','move_mh','move_timing','move_clock_adjusted','move_clock_support',
           'move_transfer','move_smoothing','move_bounds','move_parameters','threeway','threeway_support','reciprocal','mixture_witness',
           'onsets','placement','placement_support','alternatives','triplet_prior','matrix_sensitivity','random_behavior','instruction_change','instruction_effects']
    for q in sorted(ref.iterdir()):
        if not q.is_file():continue
        if not full and q.stem not in quick:continue
        f=out/q.name
        if q.name=='cmr_refcheck.json' and os.name!='nt':
            skip.append(q.name);continue
        if q.name in ['flow_new.json','paz_flow.json'] and not raw:
            skip.append(q.name);continue
        err=0.0
        if not f.exists():status='missing'
        elif sha(f)==sha(q):status='same_bytes'
        elif q.suffix=='.csv':
            a=pd.read_csv(q);b=pd.read_csv(f)
            try:
                pd.testing.assert_frame_equal(a,b,rtol=1e-7,atol=1e-9,check_dtype=False)
                cols=a.select_dtypes('number').columns
                if len(cols):err=float(np.nanmax(np.abs(a[cols].astype(float).to_numpy()-b[cols].astype(float).to_numpy())))
                status='within_tolerance'
            except (AssertionError,ValueError)as e:status='different';print(q.name,str(e)[:280])
        elif q.suffix=='.json':
            status='same_content'if json.loads(q.read_bytes())==json.loads(f.read_bytes())else'different'
        else:raise ValueError(q.name)
        records.append(dict(file=q.name,status=status,max_error=err))
        if status in ('missing','different'):bad.append(q.name)
    return dict(checked=len(records),inapplicable=skip,different=bad,files=records)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    for k in ['quick','full','verify']:group.add_argument('--'+k,action='store_true')
    p.add_argument('--raw',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--rebuild-cython',action='store_true',help='Optional reference check. Requires --full --raw, a reviewed public archive and Cython.')
    args=p.parse_args()
    if not __debug__:raise RuntimeError('Leave Python assertions enabled')
    if args.rebuild_cython and not(args.raw and args.full):p.error('--rebuild-cython requires --full --raw')
    if args.raw and not args.full:p.error('--raw requires --full')
    ensure_ext_metrics()
    assets=json.loads((SRC/'checksums.json').read_bytes())
    for k,h in assets.items():
        if sha(SRC/k)!=h:raise ValueError('Changed packaged input '+k)
    print('Verified inputs and reference files',len(assets),flush=True)
    if args.verify:return
    new=args.out.resolve()if args.out else SRC/'runs'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    new.mkdir(exist_ok=False,parents=True)
    A=new/'scripts';C=new/'local_penn';R=new/'results';V=new/'verify';D=new/'sources'
    for w in [C,R,D,new/'logs']:w.mkdir()
    shutil.copytree(SRC/'scripts',A);shutil.copytree(SRC/'validation',V)
    cmds=[]
    def step(cmd,text=False):
        i=len(cmds)+1;start=time.monotonic()
        print('%02d'%i,cmd[:86],flush=True)
        log=new/'logs'/('%02d.log'%i)
        code=[sys.executable,'-B','-c',"import sys;sys.path.insert(0,'scripts');"+cmd]if text else [sys.executable,'-B','scripts/'+cmd.split()[0]+'.py',*cmd.split()[1:]]
        with log.open('w',encoding='utf8')as f:rc=subprocess.run(code,cwd=new,stdout=f,stderr=subprocess.STDOUT).returncode
        cmds.append(dict(analysis=cmd,seconds=round(time.monotonic()-start,2),exit_code=rc))
        (new/'steps.json').write_text(json.dumps(cmds,indent=1),encoding='utf8')
        if rc:
            print(log.read_text(encoding='utf8',errors='replace')[-980:]);raise SystemExit(rc)
    def emit(q):return shutil.copyfile(q,C/q.name)
    if args.raw:
        for item in json.loads((SRC/'sources.json').read_bytes()):
            file=args.raw.resolve()/item['file']
            if sha(file)!=item['sha256']:raise ValueError('Source hash mismatch '+file.name)
            shutil.copyfile(file,D/file.name)
        for cmd in ['penn_design','penn_sem','penn_split','word_layout','word_data development','word_data validation',
                    'word_external_design','word_sem_extra','word_external','entry_norms','triplet_data']:step(cmd)
        step("from word_balanced import *;np.save(C/'transfer_index.npy',prior_codes())",True)
        for cmd in ['new_data','paz_design','paz_outcomes','score_recheck','paz_timing','cmr_study','cm_vectors']:step(cmd)
        for q in sorted((SRC/'inputs').glob('*')):
            if '.part' in q.name:continue
            if q.name.startswith('short_')or q.stem=='frozen_group':emit(q)
            else:equal_raw(q,C/q.name)
    else:
        for q in sorted((SRC/'inputs').glob('*')):
            if '.part' not in q.name:emit(q)
    step("import numpy as np;from pathlib import Path;p=Path('local_penn');d=np.load(p/'trials_ext1.npz');ss=[set(d['session'][d['person']==i])for i in np.unique(d['person'])];w=[i for i,s in enumerate(ss)if {0,1,2}<=s and max(s)>=3];np.testing.assert_array_equal(w,np.load(p/'short_TS.npz')['which']);assert len(w)==177",True)
    for cmd in ['b1_entry','b3_instruction','check_instructions','triplet_prior','front_paths','placement','move_design','threeway','competition','mirror'+(' sources/usf.txt'if args.raw else''),'move_predict 4000','reciprocal','witness']:step(cmd)
    if args.full:
        step('portable')
        equal_raw(SRC/'inputs'/'frozen_group.npz',C/'frozen_group.npz')
        for cmd in ['b2_frozen','triplet_check','entry_replay transfer']:step(cmd)
        step("from entry_choice import profile;profile('transfer')",True)
        for cmd in ['order_test all','practice','reallocation 4000']:step(cmd)
        if args.rebuild_cython:
            step('cmr_reference_build')
            for x in ['1469 61013 printed','1469 64013 square','384 60061 fit']:step('cmr_reference_run '+x)
        if os.name=='nt':step('context_run check')
        for cmd in ['context_run printed:32 square:12 literal:6 mixed:12 modality:12 gaussian:12','context_diagnostics','context_compare',
                    'entry_routes','context_position','end_start','move_cmr','context_gain','recalibrate','recal_evaluate']:step(cmd)
        equal_raw(SRC/'validation'/'recal_locked.npz',C/'recal_locked.npz')
        subprocess.run([sys.executable,'-B',str(SRC/'build_tables.py'),str(R),str(new/'tables')],cwd=new,check=True)
    summary=compare(new,args.full,bool(args.raw))
    summary.update(mode='full'if args.full else'quick',raw=bool(args.raw),cython=args.rebuild_cython,python=sys.version.split()[0],steps=len(cmds))
    if args.full:
        summary['table_differences']=[f.name for f in (new/'tables').glob('*.tex')if not (SRC.parent/'LaTeX'/'supplement'/'tables'/f.name).exists()or sha(f)!=sha(SRC.parent/'LaTeX'/'supplement'/'tables'/f.name)]
    (new/'replay.json').write_text(json.dumps(summary,indent=1),encoding='utf8')
    print({k:v for k,v in summary.items() if k!='files'},flush=True)
    if summary['different']:raise SystemExit(2)
if __name__=='__main__':main()
