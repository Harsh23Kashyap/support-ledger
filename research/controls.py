"""Boundary hand cases, malformed inputs, corruptions and preserved-output replay."""
from pathlib import Path
import argparse,copy,json,subprocess,sys,tempfile,time
from source_adapter import score
from study import evaluate,validate
from check import check_row
ROOT=Path(__file__).resolve().parents[1]
def close(a,b):assert abs(a-b)<1e-12,(a,b)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--skip-replay',action='store_true');args=parser.parse_args();start=time.perf_counter();cases=json.loads((ROOT/'inputs/cohort.json').read_text());rows=json.loads((ROOT/'results/study.json').read_text())
 def pick(s,k,r,p='cobalt northern station',padding=0):return next(c for c in cases if (c['semantic_mask'],c['keyword_mask'],c['read_mask'],c['predicted'],c['padding'])==(s,k,r,p,padding))
 known=0
 a=evaluate(pick(1,1,1));close(a['components']['r_t'],.15);close(a['search_indicators']['distinct-support'],0);close(a['search_indicators']['proportional-support'],.5);known+=1
 a=evaluate(pick(1,2,3));close(a['components']['r_t'],.15);close(a['search_indicators']['distinct-support'],1);close(a['components']['r_e'],1);known+=1
 a=evaluate(pick(1,2,3,'cobalt'));close(a['components']['r_a'],.5);close(a['components']['r_eff'],0);known+=1
 a=evaluate(pick(1,2,3,'cobalt northern'));close(a['components']['r_a'],.8);assert a['components']['r_eff']>0;known+=1
 a=evaluate(pick(0,0,0));close(a['components']['r_e'],0);close(a['components']['r_t'],0);known+=1
 a=evaluate(pick(7,7,7));close(a['components']['r_e'],.8);known+=1
 a=evaluate(pick(1,2,3));b=evaluate(pick(1,2,3,padding=4));assert a['components']['sem_surfaced']==b['components']['sem_surfaced'];close(a['components']['r_eff']-b['components']['r_eff'],.06);known+=1
 c=copy.deepcopy(pick(0,0,0));c['sequence']='<answer>amber</answer><answer>cobalt northern station</answer>';close(score(c)['r_a'],1);known+=1
 c['sequence']='<answer>cobalt northern station</answer>'*11;close(score(c)['r_a'],.25);close(score(c)['r_eff'],0);known+=1
 c['sequence']='<answer>The cobalt, northern station!</answer>';close(score(c)['r_a'],1);known+=1
 bad=[]
 for key,value in [('semantic_mask',-1),('keyword_mask',8),('read_mask',True),('padding',1),('target',[]),('gold_titles',[])]:
  c=copy.deepcopy(cases[0]);c[key]=value;bad.append(c)
 c=copy.deepcopy(cases[0]);c['read_mask']=1;bad.append(c)
 for c in bad:
  try:validate(c)
  except ValueError:pass
  else:raise AssertionError('Malformed context accepted')
 detected=0;c=cases[0];r=rows[0]
 for field in ['r_a','r_e','r_t','r_eff','total','turns_used']:
  mutant=copy.deepcopy(r);mutant['components'][field]+=.1
  try:check_row(c,mutant)
  except AssertionError:detected+=1
  else:raise AssertionError(field)
 for field in ['gold_read','gold_surfaced','distractors_read']:
  mutant=copy.deepcopy(r);mutant[field]+=1
  try:check_row(c,mutant)
  except AssertionError:detected+=1
  else:raise AssertionError(field)
 mutant=copy.deepcopy(r);mutant['components']['retrieved_titles']=['invented']
 try:check_row(c,mutant)
 except AssertionError:detected+=1
 else:raise AssertionError('Set corruption undetected')
 if not args.skip_replay:
  with tempfile.TemporaryDirectory() as t:
   out=Path(t);subprocess.run([sys.executable,str(ROOT/'research/study.py'),'--output',str(out)],check=True,capture_output=True)
   for n in ['study.json','summary.json']:assert (out/n).read_bytes()==(ROOT/'results'/n).read_bytes(),n
   subprocess.run([sys.executable,str(ROOT/'research/check.py'),'--results',str(out),'--report',str(out/'independent.json')],check=True,capture_output=True)
 report=dict(passed=True,hand_cases=known,invalid_contexts_rejected=len(bad),planted_corruptions_detected=detected,clean_replay_byte_identical=not args.skip_replay,fresh_outputs_independently_checked=not args.skip_replay,original_outputs_preserved=True,seconds=time.perf_counter()-start)
 (ROOT/'analysis').mkdir(exist_ok=True);(ROOT/'analysis/controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
