"""Package preserved traces into checksum-bound static shards."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parent;out=ROOT/'website';(out/'data').mkdir(parents=True,exist_ok=True)
cases=json.loads((ROOT/'inputs/cohort.json').read_text());rows=json.loads((ROOT/'results/study.json').read_text());chunks={};index=[]
for start in range(0,len(cases),100):
 name=f'traces-{start//100+1:02}.json';records=[dict(context=c,result=r) for c,r in zip(cases[start:start+100],rows[start:start+100])];b=(json.dumps(records,separators=(',',':'))+'\n').encode();(out/'data'/name).write_bytes(b);chunks[name]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
 for c,r in zip(cases[start:start+100],rows[start:start+100]):index.append(dict(id=c['id'],semantic_mask=c['semantic_mask'],keyword_mask=c['keyword_mask'],read_mask=c['read_mask'],answer=c['predicted'],answer_f1=r['components']['r_a'],turns=r['components']['turns_used'],gold_read=r['gold_read'],gold_surfaced=r['gold_surfaced'],totals=r['totals'],reduced=r['totals']['distinct-support']<r['totals']['source']-1e-12,chunk=name))
(out/'data/index.json').write_text(json.dumps(dict(cases=index,chunks=chunks,summary=json.loads((ROOT/'results/summary.json').read_text()),seal=json.loads((ROOT/'inputs/seal.json').read_text()),examples=json.loads((ROOT/'navigation-examples.json').read_text())),separators=(',',':'))+'\n')
for f in (ROOT/'src').glob('*'):shutil.copy2(f,out/f.name)
shutil.copy2(ROOT/'PROTOCOL.md',out/'PROTOCOL.md')
(out/'404.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Trace not found — Support Ledger</title><body><h1>This route is outside the ledger.</h1><a href="/support-ledger/">Return to Support Ledger</a></body></html>\n')
print('Built',len(chunks),'shards and',len(index),'saved traces')
