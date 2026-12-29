"""Re-run the original in-house extraction up to its failed assertion with a single diagnostic hook. No external code executed."""
from pathlib import Path
import json,hashlib,difflib,sys
import numpy as np
P=Path(__file__).resolve().parents[1]
V=P/'verify';S=P/'scripts';C=P/'local_penn'
old=V/'paz_before_flag_check.py.txt';new=S/'paz_outcomes.py'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(old)=='0520efc3e0610bce241580f794065e53a63ac5579a66ff7417e4523ba96aadaa'
assert sha(old)==json.loads((V/'ORDER_PREP.json').read_bytes())['files']['scripts/paz_outcomes.py']
before=old.read_text(encoding='utf8');after=new.read_text(encoding='utf8')
(V/'scorer.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='before',tofile='after')),encoding='utf8')
assert before.count("assert counts['discrepancies']==0,counts")==1
checked=before.replace("assert counts['discrepancies']==0,counts","return rank, counts")
env={'__name__':'old_extraction'};exec(compile(checked,'archived_inhouse_diagnostic','exec'),env)
a,t=env['extract']();cur=dict(np.load(C/'paz_scored.npz'));b=cur['rank']
assert a.shape==b.shape and t['discrepancies']==4064
take=cur['length']!=18
results=dict(initial_sha256=sha(old),current_sha256=sha(new),initial_checks=t,rank_mismatch=int((a!=b).sum()),
   test_mismatch=int((a[take]!=b[take]).sum()),first_mismatch=int(((a==1)!=(b==1)).sum()),
   trial_count=len(a),test_lists=int(take.sum()),data_sha256=hashlib.sha256(a.tobytes()).hexdigest())
assert results['rank_mismatch']==0
print(results)
(V/'scorer_recheck.json').write_text(json.dumps(results,indent=2),encoding='utf8')
