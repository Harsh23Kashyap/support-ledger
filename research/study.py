"""Audit a frozen authored cohort with three fixed search-bonus definitions."""
from pathlib import Path
from collections import defaultdict
import argparse,hashlib,itertools,json,platform,sys,time
from source_adapter import score,EXTRACTION
ROOT=Path(__file__).resolve().parents[1];METHODS=['source','distinct-support','proportional-support'];TOL=1e-12

def validate(c):
 for k in ['semantic_mask','keyword_mask','read_mask']:
  if type(c[k]) is not int or not 0<=c[k]<8:raise ValueError('Mask outside three-title domain')
 if c['read_mask']&~(c['semantic_mask']|c['keyword_mask']):raise ValueError('Read before surfacing')
 if c['padding'] not in [0,2,4] or len(c['tool_interact_info'])!=3+c['read_mask'].bit_count()+c['padding'] or len(c['tool_interact_info'])>10:raise ValueError('Invalid event/turn context')
 if not c['target'] or not c['gold_titles']:raise ValueError('Missing gold labels')

def evaluate(c):
 validate(c);r=score(c);sg=set(r['sem_surfaced']);kg=set(r['kw_surfaced']);gold=set(r['gt_titles']);read=set(r['retrieved_titles']);both=bool(sg) and bool(kg);distinct=any(a!=b for a in sg for b in kg);proportion=len(sg|kg)/len(gold) if both else 0
 base=r['r_a']+.7*r['r_e']+r['r_eff'];totals={'source':r['total'],'distinct-support':base+.15*distinct,'proportional-support':base+.15*proportion}
 return dict(id=c['id'],components=r,search_indicators={'source':int(both),'distinct-support':int(distinct),'proportional-support':proportion},totals=totals,gold_read=len(read&gold),distractors_read=len(read-gold),gold_surfaced=len(sg|kg))

def ranking(rows,axis):
 groups=defaultdict(list)
 for r in rows:groups[(r['components']['r_a'],r['components']['turns_used'])].append(r)
 outcomes={m:dict(conflict=0,tie=0,prefers_more=0) for m in METHODS};changes={m:dict(removed=0,introduced=0,unchanged_conflict=0) for m in METHODS[1:]};strata=defaultdict(lambda:dict(pairs=0,source_conflicts=0,distinct_conflicts=0,proportional_conflicts=0));pairs=0;examples=[]
 for group in groups.values():
  for x,y in itertools.combinations(group,2):
   if x[axis]==y[axis]:continue
   low,high=(x,y) if x[axis]<y[axis] else (y,x);status={};pairs+=1
   for m in METHODS:
    d=high['totals'][m]-low['totals'][m];status[m]='conflict' if d< -TOL else 'prefers_more' if d>TOL else 'tie';outcomes[m][status[m]]+=1
   for m in METHODS[1:]:
    if status['source']=='conflict' and status[m]!='conflict':changes[m]['removed']+=1
    elif status['source']!='conflict' and status[m]=='conflict':changes[m]['introduced']+=1
    elif status['source']==status[m]=='conflict':changes[m]['unchanged_conflict']+=1
   key=f'distractor_reads_low={low["distractors_read"]},high={high["distractors_read"]};surfaced_low={low["gold_surfaced"]},high={high["gold_surfaced"]}'
   s=strata[key];s['pairs']+=1
   for m,k in zip(METHODS,['source_conflicts','distinct_conflicts','proportional_conflicts']):s[k]+=status[m]=='conflict'
   if len(examples)<12 and status['source']!=status['distinct-support']:examples.append(dict(low=low['id'],high=high['id'],status=status))
 return dict(axis=axis,matched_pairs=pairs,outcomes=outcomes,changes=changes,strata=dict(sorted(strata.items())),navigation_examples_posthoc=examples)

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'results');a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True);assert not (out/'study.json').exists(),'Use a fresh --output directory'
 start=time.perf_counter();raw=(ROOT/'inputs/cohort.json').read_bytes();seal=json.loads((ROOT/'inputs/seal.json').read_text());assert hashlib.sha256(raw).hexdigest()==seal['cohort_sha256'];assert hashlib.sha256((ROOT/'PROTOCOL.md').read_bytes()).hexdigest()==seal['protocol_sha256'];cases=json.loads(raw);rows=[evaluate(c) for c in cases]
 data=(json.dumps(rows,separators=(',',':'))+'\n').encode();(out/'study.json').write_bytes(data)
 comparison={m:dict(unchanged=sum(abs(r['totals'][m]-r['totals']['source'])<=TOL for r in rows),reduced=sum(r['totals'][m]<r['totals']['source']-TOL for r in rows),increased=sum(r['totals'][m]>r['totals']['source']+TOL for r in rows)) for m in METHODS[1:]}
 summary=dict(cases=len(rows),cohort_sha256=seal['cohort_sha256'],study_sha256=hashlib.sha256(data).hexdigest(),controls_vs_source=comparison,primary=ranking(rows,'gold_read'),secondary=ranking(rows,'gold_surfaced'),source_extraction=EXTRACTION)
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'execution.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),seconds=time.perf_counter()-start),indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k not in ['primary','secondary']},indent=2));print(json.dumps({k:{a:b for a,b in summary[k].items() if a in ['matched_pairs','outcomes','changes']} for k in ['primary','secondary']},indent=2))
if __name__=='__main__':main()
