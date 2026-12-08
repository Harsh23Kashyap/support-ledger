"""Independent rational oracle over input masks, with integer pair comparisons."""
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
import argparse,hashlib,itertools,json,time
ROOT=Path(__file__).resolve().parents[1];METHODS=['source','distinct-support','proportional-support'];NAMES=['atlas observatory','beacon conservatory','canal museum']
def bits(mask):return {i for i in range(3) if mask&(1<<i)}
def answer_f1(pred,gold):
 a=pred.split();b=gold.split();shared=sum(min(a.count(t),b.count(t)) for t in set(a)&set(b));return F(2*shared,len(a)+len(b)) if shared else F(0)
def oracle(c):
 s,k,r=map(bits,[c['semantic_mask'],c['keyword_mask'],c['read_mask']]);gold={0,1};sg=s&gold;kg=k&gold;ra=answer_f1(c['predicted'],c['target'][0]);rr=F(2*len(r&gold),len(r)+2);turns=3+len(r)+c['padding'];eff=F(3,20)*F(max(0,10-turns),10) if ra>F(1,2) else F(0);both=bool(sg and kg);distinct=any(x!=y for x in sg for y in kg);prop=F(len(sg|kg),2) if both else F(0);base=ra+F(7,10)*rr+eff
 return dict(ra=ra,rr=rr,eff=eff,turns=turns,sem=[NAMES[i] for i in sorted(sg)],kw=[NAMES[i] for i in sorted(kg)],read=[NAMES[i] for i in sorted(r)],indicators=[F(both),F(distinct),prop],totals=[base+F(3,20)*x for x in [F(both),F(distinct),prop]],gold_read=len(r&gold),gold_surfaced=len((s|k)&gold),distractors_read=len(r-gold))
def check_row(c,row):
 e=oracle(c);r=row['components'];assert c['id']==row['id'];assert r['turns_used']==e['turns'];assert r['answer']==c['predicted'];assert r['sem_surfaced']==e['sem'] and r['kw_surfaced']==e['kw'] and r['retrieved_titles']==e['read'] and r['gt_titles']==NAMES[:2]
 count=0
 for key,value in [('r_a',e['ra']),('r_e',e['rr']),('r_t',F(3,20)*e['indicators'][0]),('r_eff',e['eff']),('total',e['totals'][0])]:assert abs(r[key]-float(value))<1e-12,(c['id'],key);count+=1
 for i,m in enumerate(METHODS):assert abs(row['totals'][m]-float(e['totals'][i]))<1e-12 and abs(row['search_indicators'][m]-float(e['indicators'][i]))<1e-12;count+=2
 for key in ['gold_read','gold_surfaced','distractors_read']:assert row[key]==e[key];count+=1
 return e,count

def pair_audit(exact,axis):
 groups=defaultdict(list)
 for c,e in exact:groups[(e['ra'],e['turns'])].append((c,e))
 out={m:dict(conflict=0,tie=0,prefers_more=0) for m in METHODS};changes={m:dict(removed=0,introduced=0,unchanged_conflict=0) for m in METHODS[1:]};strata=defaultdict(lambda:dict(pairs=0,source_conflicts=0,distinct_conflicts=0,proportional_conflicts=0));pairs=0
 for group in groups.values():
  for i in range(len(group)):
   for j in range(i+1,len(group)):
    ca,a=group[i];cb,b=group[j]
    if a[axis]==b[axis]:continue
    lo,hi=(a,b) if a[axis]<b[axis] else (b,a);status=[];pairs+=1
    for m,n in zip(METHODS,range(3)):
     # Every rational score on this fixed domain is an integer multiple of1/3000.
     x=hi['totals'][n]*3000;y=lo['totals'][n]*3000;assert x.denominator==y.denominator==1
     v='conflict' if x<y else 'prefers_more' if x>y else 'tie';status.append(v);out[m][v]+=1
    for n,m in enumerate(METHODS[1:],1):
     if status[0]=='conflict':changes[m]['unchanged_conflict' if status[n]=='conflict' else 'removed']+=1
     elif status[n]=='conflict':changes[m]['introduced']+=1
    key=f'distractor_reads_low={lo["distractors_read"]},high={hi["distractors_read"]};surfaced_low={lo["gold_surfaced"]},high={hi["gold_surfaced"]}'
    v=strata[key];v['pairs']+=1
    for n,key2 in enumerate(['source_conflicts','distinct_conflicts','proportional_conflicts']):v[key2]+=status[n]=='conflict'
 return dict(matched_pairs=pairs,outcomes=out,changes=changes,strata=dict(strata))

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=ROOT/'results');p.add_argument('--report',type=Path,default=ROOT/'analysis/independent-validation.json');args=p.parse_args();start=time.perf_counter();raw=(ROOT/'inputs/cohort.json').read_bytes();cases=json.loads(raw);rows=json.loads((args.results/'study.json').read_text());summary=json.loads((args.results/'summary.json').read_text());seal=json.loads((ROOT/'inputs/seal.json').read_text());assert hashlib.sha256(raw).hexdigest()==seal['cohort_sha256'];assert hashlib.sha256((args.results/'study.json').read_bytes()).hexdigest()==summary['study_sha256'];assert len(cases)==len(rows)==4116
 triples={(c['semantic_mask'],c['keyword_mask'],c['read_mask']) for c in cases};expected={(s,k,r) for s in range(8) for k in range(8) for r in range(8) if not r&~(s|k)};assert triples==expected and len(triples)==7**3==343
 keys={(c['semantic_mask'],c['keyword_mask'],c['read_mask'],c['predicted'],c['padding']) for c in cases};assert len(keys)==4116
 exact=[];checked=0
 for c,row in zip(cases,rows):
  assert c['id']==len(exact)+1 and c['padding'] in [0,2,4] and 0<=len(c['tool_interact_info'])<=10
  e,n=check_row(c,row);assert len(c['tool_interact_info'])==e['turns'];exact.append((c,e));checked+=n
 reports={}
 for name,axis in [('primary','gold_read'),('secondary','gold_surfaced')]:
  a=pair_audit(exact,axis)
  for k,v in a.items():assert summary[name][k]==v,(name,k)
  for pair in summary[name]['navigation_examples_posthoc']:
   lo=exact[pair['low']-1][1];hi=exact[pair['high']-1][1];assert lo[axis]<hi[axis] and lo['ra']==hi['ra'] and lo['turns']==hi['turns']
   for i,m in enumerate(METHODS):assert pair['status'][m]==('conflict' if hi['totals'][i]<lo['totals'][i] else 'prefers_more' if hi['totals'][i]>lo['totals'][i] else 'tie')
  reports[name]=dict(pairs=a['matched_pairs'],all_counts_changes_and_strata_match=True)
 for i,m in enumerate(METHODS[1:],1):
  actual=dict(unchanged=0,reduced=0,increased=0)
  for _,e in exact:actual['reduced' if e['totals'][i]<e['totals'][0] else 'increased' if e['totals'][i]>e['totals'][0] else 'unchanged']+=1
  assert actual==summary['controls_vs_source'][m]
 report=dict(passed=True,cases=4116,evidence_contexts=343,numeric_fields=checked,all_sets_answers_turns_and_coverage_checked=True,rankings=reports,seconds=time.perf_counter()-start,scope='Independent masks/Fraction arithmetic and integer pair comparisons; no source adapter or scorer imports')
 args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
