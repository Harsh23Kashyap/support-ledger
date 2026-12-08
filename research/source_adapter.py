"""Execute reviewed pure source helpers and the original scalar reward block."""
from pathlib import Path
import ast,hashlib,re,string
from collections import Counter
from types import SimpleNamespace
from typing import List
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'vendor/grasp/grasp_hybrid_eff.py'
EXPECTED='8cbee533e60f7a841011de116c4e8d0247a03e5704c2bcf9e22a3dcae5190378'
raw=SOURCE.read_bytes();assert hashlib.sha256(raw).hexdigest()==EXPECTED
module=ast.parse(raw)
constants=['W_R_E','W_HYBRID','W_R_EFF','MAX_TURNS','RA_GATE','_READ_CHUNK_TITLE_RE','_SEARCH_HEADER_RE']
functions=['_normalize','_compute_f1_score','_ra_f1_check','_extract_answer','_titles_from_read_chunk_calls','_titles_from_search_obs','_gold_surfaced_by','_doc_coverage_f1']
selected=[n for n in module.body if (isinstance(n,ast.FunctionDef) and n.name in functions) or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in n.targets))]
assert len(selected)==len(constants)+len(functions)
cls=next(n for n in module.body if isinstance(n,ast.ClassDef) and n.name=='GRASPHybridEffRewardManager');call=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__call__');loop=next(n for n in call.body if isinstance(n,ast.For))
def assignment(n,name):return isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)
a=next(i for i,n in enumerate(loop.body) if assignment(n,'target_answers'));b=next(i for i,n in enumerate(loop.body) if assignment(n,'total'));block=loop.body[a:b+1]
namespace=dict(re=re,string=string,Counter=Counter,List=List)
exec(compile(ast.fix_missing_locations(ast.Module(body=selected,type_ignores=[])),str(SOURCE),'exec'),namespace)
body=ast.parse('def isolated(ground_truth, item, seq_str):\n return locals()').body[0];body.body=block+[body.body[0]]
exec(compile(ast.fix_missing_locations(ast.Module(body=[body],type_ignores=[])),str(SOURCE),'exec'),namespace)
def score(c):
 info=c['tool_interact_info'];item=SimpleNamespace(non_tensor_batch=dict(tool_interact_info=info));v=namespace['isolated'](dict(target=c['target'],supporting_titles=c['gold_titles']),item,c['sequence'])
 return {k:(sorted(v[k]) if isinstance(v[k],set) else v[k]) for k in ['r_a','r_e','r_t','r_eff','total','turns_used','sem_surfaced','kw_surfaced','retrieved_titles','gt_titles','answer']}
EXTRACTION=dict(source_sha256=EXPECTED,functions=functions,constant_names=constants,original_scalar_lines=[block[0].lineno,block[-1].end_lineno],excluded='Imports of torch/NumPy/verl, class initialization, tensor placement, distributed rollout and logging are not executed; helpers and scalar block are compiled unchanged from pinned source AST')
