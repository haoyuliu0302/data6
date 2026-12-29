"""Regenerate the LaTeX tables from output files, without altering any hand-edited manuscript."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
R=Path(sys.argv[1])if len(sys.argv)>1 else P/'reference'
dest=Path(sys.argv[2])if len(sys.argv)>2 else P/'generated_tables'
dest.mkdir(parents=True,exist_ok=True)
def read(n):return pd.read_csv(R/(n+'.csv'))
def pick(d,**cols):
    z=d
    for k,v in cols.items():z=z[z[k]==v]
    assert len(z)==1,(len(z),cols)
    return z.iloc[0]
def f(u,k=1,scale=100):
    if pd.isna(u):return '---'
    t=u*scale
    if abs(t)<.5*10**-k:t=0
    return f'{t:.{k}f}'.replace('-',r'\mn{}')
def n(u):return f'{u:,.0f}'
def ci(a,k=1,scale=100,e='est',l='lo',u='hi'):
    y=lambda v:f(a[v],k,scale)
    return y(e)+' ['+y(l)+', '+y(u)+']'
def table(file,cap,headers,align,rows,notes=None):
    text=[r'\begin{table}[!ht]',r'\centering',r'\caption{'+cap+'}',r'\label{tab:'+file+'}',r'\small\setlength{\tabcolsep}{3pt}',
          r'\begin{tabular*}{.99\linewidth}{@{\extracolsep{\fill}}'+align+'@{}}',r'\toprule',' & '.join(headers)+r'\\',r'\midrule']
    for row in rows:
        if row is None:
            text.append(r'\midrule')
            continue
        assert len(row)==len(headers)==len(align),(file,row)
        text.append(' & '.join(row)+r'\\')
    text.extend([r'\bottomrule',r'\end{tabular*}'])
    if notes:text.append(r'\par\smallskip\begin{minipage}{.99\linewidth}\small '+notes+r'\end{minipage}')
    text.append(r'\end{table}')
    (dest/(file+'.tex')).write_text('\n'.join(text)+'\n',encoding='utf8')
study={'immediate':'PEERS 1','paz1':'Online 1','paz2':'Online 2','delayed':'PEERS 4','random':'Random'}
core=list(study)[:3]
all_names=list(study)
d=read('move_profile')
def role(k,y,c,s='std',off=0,unit='mean'):
    return pick(d,task=k,unit=unit,mode=s,offset=off,endpoint=y,compare=c)
rows=[]
for k in all_names:
    m=role(k,'B','AB')
    rows.append([study[k],n(m.AB),n(m.W),n(m.BC)]+[f(role(k,'B',t).est)for t in ['AB','W','BC']]+[f(role(k,'hitB',t).est)for t in ['AB','W','BC']])
table('samples','Lists by ending, percentage starting with B (first), and percentage reporting B anywhere (ever).',
    ['Study','AB','W','BC','First AB','First W','First BC','Ever AB','Ever W','Ever BC'],'lrrrrrrrrr',rows,
    'The first three numeric columns count lists. Online rates average four design cells. PEERS 4 and the random lists are separate checks.')
rows=[]
for k in core:
 for c in ['AB-W','BC-W']:
    a=role(k,'B',c)
    rows.append([study[k],c,ci(a),ci(a,l='band6_lo',u='band6_hi'),ci(role(k,'hitB',c))])
table('bands','Differences from the weak reference in points. Simultaneous intervals cover the six B-start comparisons only.',
    ['Study','Link','First, pointwise','First, simultaneous','Ever, pointwise'],'llrrr',rows)
x=read('threeway');rows=[]
for k in all_names[:-1]:
 a=pick(x,task=k,match='word_mate',outcome='B',contrast='BC-AB')
 rows.append([study[k],n(a.cells),n(a.words),n(a.AB),n(a.W),n(a.BC)]+[f(a['rate_'+key]) for key in ['AB','W','BC']]+[ci(a)])
table('common','Joint lexical overlap. The last four columns give matched B-start percentages and the partner-side difference in points.',
 ['Study','Sets','Words','AB','W','BC',r'AB \%',r'W \%',r'BC \%','BC minus AB'],'lrrrrrrrrr',rows)
rows=[]
for k in core:
 for c in ['AB-W','BC-W','BC-AB']:
    m=pick(x,task=k,match='word_mate',outcome='B',contrast=c)
    z=pick(x,task=k,match='word_mate',outcome='hitB',contrast=c)
    rows.append([study[k],c,ci(m),ci(m,l='lex_lo',u='lex_hi'),ci(m,l='sum_lo',u='sum_hi'),ci(z)])
table('commonCI','Matched B starts under three uncertainty estimates and eventual recall of B with participant intervals. Entries in points.',['Study','Link','People','B words','Variance sum','Ever, people'],'llrrrr',rows)
rows=[]
for k in core:
 for match,name in [('word','Word B'),('person','Participant')]:
    a=pick(x,task=k,match=match,outcome='B',contrast='BC-AB')
    rows.append([study[k],name,n(a.cells),n(a.people),n(a.AB),n(a.W),n(a.BC),ci(a)])
table('othermatch','Alternative matches for BC minus AB within each design cell.',['Study','Attribute','Sets','People','AB','W','BC','Difference (pp)'],'llrrrrrr',rows)
a=read('matrix_sensitivity');adjust=read('move_adjusted')
rows=[]
for k in core:
 for c in ['AB-W','BC-W']:
    m=[role(k,'B',c,method) for method in ['std','valid','isolated']]
    rows.append([study[k],c]+[f(v.est)for v in m]+[f(pick(a,task=k,endpoint='B',compare=c).est),f(role(k,'B',c,'word2vec').est)if k!='immediate'else'---',ci(pick(adjust,task=k,by='full',compare=c,metric='B'))])
table('sensitivity','B starts in points. Each sensitivity analysis changes one feature of the primary comparison.',['Study','Link','Main','Valid','Isolated','WAS','word2vec','Adjusted'],'llrrrrrr',rows)
tm=read('move_timing');rows=[]
for k in core[1:]:
 for mod in ['v','a','both']:
    z=lambda s,c='BC-AB':pick(tm,study=k,sample='all',mod=mod,timing=s,contrast=c,metric='B')
    rows.append([study[k],{'v':'Visual','a':'Auditory','both':'Combined'}[mod],ci(z('AB_shorter')),ci(z('BC_shorter')),ci(z('BC_shorter_minus_AB_shorter'))])
table('clock','Side differences in B starts (BC minus AB) by shorter gap. The last column subtracts the first timing contrast from the second.',['Study','Input','A--B shorter','B--C shorter','Difference (pp)'],'llrrr',rows)
rows=[]
for k in core[1:]:
 for channel in ['v','a']:
    for length in ['12','24']:
        group=k+channel+length
        v=role(k,'B','AB-W',unit=group);u=role(k,'B','BC-W',unit=group)
        rows.append([study[k],('Visual 'if channel=='v'else'Auditory ')+length,n(v.AB),n(v.W),n(v.BC),ci(v),ci(u)])
table('cells','Online studies by modality and list length. Counts precede B-start differences in points.',['Study','Input','AB','W','BC','AB minus W','BC minus W'],'llrrrrr',rows)

rows=[]
for k in core:
 for code,early,late in [('AB','A','B'),('BC','B','C')]:
    t=code+'-W'
    m=lambda y:role(k,y,t)
    rows.append([study[k],t,f(m(early).est),f(m(late).est),ci(m(early+'or'+late)),ci(m(early+'then'+late)),f(m(late+'then'+early).est),ci(m('hit'+late))])
table('paths','Opening and eventual recovery, differences from W in percentage points. Early and late refer to study order within the pair.',['Study','Link','Early','Late','Either first','Forward','Reverse','Late ever'],'llrrrrrr',rows)
on=read('onsets');rows=[]
for k in all_names:
    val=lambda key:pick(on,task=k,scope='all',metric=key)
    rows.append([study[k],n(val('diff_last').n_strong),n(val('diff_last').n_weak)]+[f(val(i).est)for i in ['diff_last','diff_pen_then_last','start_component','follow_component','diff_last_ever']])
table('onsets','Broader last-pair comparison. Changes in points across strong and weak B--C links, regardless of A.',['Study','Strong','Weak','C first','B then C','Start term','Follow term','C ever'],'lrrrrrrr',rows)
tr=read('triplet_prior');rows=[]
for key,desc in [('start456','Any final three first'),('start4','Position 4 first'),('start5','Position 5 first'),('start6','Position 6 first'),('direct456','Open with 4, 5, 6'),('direct56','Open with 5, 6'),('hit6','Position 6 ever')]:
    u=pick(tr,histories='unique_histories',endpoint=key,subset='all_trials')
    w=pick(tr,histories='all_labels',endpoint=key,subset='all_trials')
    rows.append([desc,f(u.NT),f(u.T2),ci(u),ci(w)])
table('triplets','Six-word Experiment 2. NT and T2 percentages use distinct histories. Differences are T2 minus NT, in points.',['Endpoint','NT','T2','Distinct histories','All released labels'],'lrrrr',rows)
m=read('move_cmr');cal=read('context_diagnostics');rows=[]
for key,label in [('printed','Table 4'),('square','Squared notebook noise'),('literal','Literal notebook'),('mixed','Full study schedule'),('modality','Modality estimates'),('gaussian','Gaussian draws')]:
    g=lambda z:pick(m,scope='std',model=key,endpoint='B',compare=z)
    r=g('BC-AB');p=pick(cal,model=key,metric='matched_pfr')
    rows.append([label,n(r.reps),f(p.mae,2),f(g('AB-W').prediction),f(g('BC-W').prediction),f(r.prediction),ci(r)])
table('cmr','Position-11 predictions. MAE averages absolute first-recall errors across the 12 positions, in points. The gap is human minus model for the side difference, conditional on each parameter setting.',['Specification','Runs','MAE','AB$-$W','BC$-$W','BC$-$AB','Gap (pp)'],'lrrrrrr',rows)
gg=read('move_gain');rows=[]
for name,label in [('human','Human'),('scale0','0'),('scale0.5','0.5'),('scale1','1.0'),('scale1.5','1.5'),('scale2','2.0'),('first_race','First race'),('no_semantic_input_this_race','First race without semantics')]:
    ss=gg[gg.name==name].groupby('condition').B.mean()
    rows.append([label]+[f(v)for v in [ss['AB'],ss['W'],ss['BC'],ss['AB']-ss['W'],ss['BC']-ss['W'],ss['BC']-ss['AB']]])
table('scales','B starts by semantic weight. The first three numeric columns are percentages and the final three are differences in points.',['Multiplier or comparison','AB','W','BC','AB$-$W','BC$-$W','BC$-$AB'],'lrrrrrr',rows)

m=read('move_transfer');rows=[]
for key,label in [('unchanged','Weak baseline'),('pair_weight','Weight both'),('within','Divide within pair'),('earlier','Earlier only'),('later','Later only'),('redirect','Fixed fraction'),('fixed_BC','Always shift B vs. C'),('both','Total and division')]:
    a1,a2=[pick(m,task=l,link='AB',unit='mean',offset=0,method=key)for l in core[1:]]
    def gain(t):return ci(t,3,1,'within_gain') if key!='within'else'reference'
    rows.append([label,f(a1.loss,3,1),gain(a1),f(a2.loss,3,1),gain(a2)])
table('transfer','Log loss and advantage of within-pair division over each row, in bits per AB list. Positive advantages favor the within-pair rule.',['Rule','Online 1','Advantage','Online 2','Advantage'],'lrrrr',rows)
rows=[]
for l in core[1:]+['random']:
 for name,off in [('AB',0),('BC',0),('AB',1),('AB',2)]:
    wo=pick(m,task=l,unit='mean',link=name,offset=off,method='unchanged')
    ea=pick(m,task=l,unit='mean',link=name,offset=off,method='earlier')
    rows.append([study[l],name,str(off),n(wo.n),ci(wo,3,1,'within_gain'),ci(ea,3,1,'within_gain')])
table('distance','Additional windows. Offset counts words after the three-position window. The entries are advantages of within-pair division in bits.',['Study','Link','Offset','Lists','Over weak baseline','Over earlier only'],'llrrcc',rows)
m=read('move_mh');rows=[]
for lab in core+['delayed','random']:
    q=lambda tag:pick(m,study=lab,link='AB',test='late_vs_unpaired',by=tag)
    who=q('person_cell')
    rows.append([study[lab],n(who.informative_units)]+[ci(q(k),2,1,'OR','lower_OR','upper_OR')for k in ['person_cell','word_cell','person_cell_task']])
table('odds','Odds of B versus C as the first response on AB versus W lists. The first numerical column counts informative participants in the person comparison.',['Study','People','Person','B identity','Person and task'],'lrrrr',rows)
m=read('reciprocal');rows=[]
for lab in ['paz1','paz2']:
 for cap in ['2','source_early','source_within','3','4','6','10']:
    a=pick(m,study=lab,restriction=cap,metric='simple');b=pick(m,study=lab,restriction=cap,metric='polynomial')
    rows.append([study[lab],f(a.factor,2,1),ci(a,2),ci(b,2),ci(b,2,l='lo4',u='hi4')if cap in ['source_early','source_within']else'---'])
table('bound','Exploratory mixture checks. Entries are the simple and joint deviations times 100. Positive values exceed the corresponding restriction.',['Study','Cap','Simple','Joint','Joint, four checks'],'lrrrr',rows)

rr=read('random_behavior');rows=[]
for k,label in [('primary','Planned'),('demographic','Demographic screen only'),('author','Published WAS file'),('glove','GloVe'),('direct','Direct association'),('deep','Deep judgment'),('shallow','Shallow judgment'),('none','No judgment'),('remote','Remote preceding report')]:
    a=pick(rr,test=k)
    rows.append([label,n(a.n),n(a.high),f(a.observed_high),f(a.observed_low),ci(a),ci(a,l='word_lo',u='word_hi')])
table('random','Earlier member reported first after another correct response, randomly assembled lists. Observed percentages and adjusted differences in points.',['Analysis','Entries','Strong',r'Strong \%',r'Weak \%','By person','By pair'],'lrrrrrr',rows)
ch=read('instruction_change');rows=[]
for sn,slab in [('all','All'),('passed','Screened')]:
 for met,tgt in [('net','Direction'),('any','Either word'),('consecutive','Successive')]:
    a=pick(ch,source='same',sample=sn,group='selective',metric=met)
    rows.append([slab,tgt,f(a['first']),f(a['second']),ci(a)])
table('strategy','Temporal minus semantic test instructions, strong minus weak, on the two lists and their paired change. Entries in points.',['Set','Measure','List 1','List 2','Change'],'llrrr',rows)
o=read('ord_delayed_balanced');rows=[]
for met,name in [('reach','Either word'),('early_if_reached','Earlier first if reached'),('net','Signed order'),('only_one_net','One-word component'),('consecutive_net','Successive component'),('separated_net','Separated component')]:
    a=pick(o,method='primary',metric=met)
    rows.append([name,f(a.strong),f(a.weak),ci(a),ci(a,l='lex_lo',u='lex_hi')])
table('reverse','Delayed PEERS 4. Reversing study order within the same person and pair. Means and strong minus weak differences scaled by 100.',['Measure','Strong','Weak','By person','By pair'],'lrrrr',rows)
rows=[]
for role0,title in [('all','All entries'),('remote','Remote'),('from_earlier','From before both'),('from_later','From after both'),('remote_distant','Remote, separated pair')]:
    row=[title]
    for lab in ['immediate','delayed']:
        a=pick(read('ord_'+lab+'_conditional'),slope='plain',controls='position',contrast=role0)
        row+=[n(a.n),ci(a)]
    rows.append(row)
table('remote','Adjusted strong minus weak differences in the probability of reporting the earlier member first after a previous report.',['Selection','PEERS 1 $n$','Difference (pp)','PEERS 4 $n$','Difference (pp)'],'lrrrr',rows)
rows=[]
q=read('practice')
for task in ['immediate','delayed']:
 for visits in ['endpoints','trend']:
    for outcome in ['entry','net']:
        a=lambda p:pick(q,task=task,visits=visits,outcome=outcome,point=p)
        rows.append([study[task],visits.title(),outcome.title(),n(a('change').clusters),f(a('first').est),f(a('last').est),ci(a('change'))])
table('visits','Early and late strong minus weak differences. The change uses participant clustering. All entries are scaled by 100 except sample size.',['Study','Visits','Outcome','People','First','Last','Change'],'lllrrrr',rows)
rows=[]
m=read('context_adjusted')
for source,code in [('USF','USF space'),('word2vec','word2vec')]:
    for target,lab in [('reach','Either'),('earlier','Earlier first'),('earlier_initial','List start'),('earlier_ongoing','Ongoing entry'),('terminal','Terminal entry')]:
        a=pick(m,config='printed',similarity=source,outcome=target,average='equal')
        rows.append([code,lab,n(a['count']),f(a.human),f(a.model),ci(a)])
table('adjcmr','Equal averages over the 11 pair positions on Online 2 short lists. Strong minus weak differences and observed minus predicted gaps, in points.',['Similarity','Measure','Positions','Human','CMR2','Gap'],'llrrrr',rows)
rows=[]
m=read('placement')
for task,tag in [('immediate','primary'),('paz1','cell'),('paz2','cell'),('delayed','primary'),('random','primary')]:
    v=lambda y:pick(m,task=task,match=tag,scope='all',metric=y)
    a=v('last')
    rows.append([study[task],n(a.ordered_pairs),n(a.n_adj),n(a.n_sep),ci(a),ci(v('last_hit'))])
table('gap','Same final word and same earlier associate. Differences in points for adjacent versus separated presentation. Online estimates also match modality.',['Study','Ordered pairs','Adjacent','Separated','Final first','Final ever'],'lrrrrr',rows)

z=read('recal_evaluation')
v=read('recal_role')
rows=[];more=[]
for name,lbl in [('published','Published')]+[('rank'+str(i),'Rank '+str(i))for i in range(1,6)]:
    a=pick(z,model=name,part='all')
    rows.append([lbl,n(a.runs),f(a.objective,2,1),f(a.spc_mae,2),f(a.pfr_mae,2),f(a.final_pfr,1),f(a.forward,1),f(a.backward,1),f(a.semantic_pct,1)])
    p=lambda source,k:pick(v,model=name,source=source,part='all',position='B',contrast=k)
    r=p('norms','BC-AB')
    more.append([lbl,f(p('norms','AB-W').predicted),f(p('norms','BC-W').predicted),f(r.predicted),ci(r),f(r.mcse,2),
             f(p('word2vec','AB-W').predicted),f(p('word2vec','BC-W').predicted)])
table('refit','Aggregate scores from genuine 12-word test lists. Column labels are defined below. Lower error or loss indicates a better match.',['Parameters','Runs','Loss','SPC','PFR','Last','Forward','Back','Semantic'],'lrrrrrrrr',rows)
table('refitrole','Predicted changes in B starts, in points. The last two columns redefine the groups with the original word2vec cutoffs. The gap is observed minus predicted BC minus AB under the common norms.',['Parameters','AB$-$W','BC$-$W','BC$-$AB','Gap [95\\% interval]','MCSE','AB$-$W','BC$-$W'],'lrrrrrrr',more)
