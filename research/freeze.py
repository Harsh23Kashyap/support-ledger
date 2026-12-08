"""Freeze feasible authored tool traces before executing any reward scoring."""
from pathlib import Path
import datetime,hashlib,itertools,json
ROOT=Path(__file__).resolve().parents[1]
TITLES=['Atlas Observatory','Beacon Conservatory','Canal Museum'];ANSWERS=['cobalt northern station','cobalt northern','cobalt','amber']
def members(mask):return [i for i in range(3) if mask&(1<<i)]
def search(mask,kind):
 tag='semantic_search' if kind=='semantic' else 'keyword_search'
 rows=[f'Chunk ID: {101+i} | Title: {TITLES[i]}'+(' (Similarity: 0.800)' if kind=='semantic' else ' | 1 sentences')+'\nMatched: Authored evidence placeholder.' for i in members(mask)]
 return dict(action=f'<{tag}>authored query</{tag}>',obs='\n\n'.join(rows) or 'No results found for: authored query')
def main():
 out=ROOT/'inputs/cohort.json';assert not out.exists(),'Preserve frozen input'
 cases=[]
 for sem,kw in itertools.product(range(8),repeat=2):
  for read in range(8):
   if read&~(sem|kw):continue
   for answer,padding in itertools.product(ANSWERS,[0,2,4]):
    calls=[search(sem,'semantic'),search(kw,'keyword')]+[dict(action=f'<read_chunk>{101+i}</read_chunk>',obs=f'[Chunk ID: {101+i} | Title: {TITLES[i]}]\nAuthored evidence placeholder.') for i in members(read)]+[search(sem,'semantic') for _ in range(padding)]+[dict(action=f'<answer>{answer}</answer>',obs='')]
    cases.append(dict(id=len(cases)+1,semantic_mask=sem,keyword_mask=kw,read_mask=read,padding=padding,predicted=answer,target=['cobalt northern station'],gold_titles=TITLES[:2],tool_interact_info=calls,sequence=f'<answer>{answer}</answer>'))
 assert len(cases)==4116
 b=(json.dumps(cases,separators=(',',':'))+'\n').encode();out.write_bytes(b)
 seal=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),cases=len(cases),evidence_contexts=343,cohort_sha256=hashlib.sha256(b).hexdigest(),protocol_sha256=hashlib.sha256((ROOT/'PROTOCOL.md').read_bytes()).hexdigest(),paper_sha256='07b639789b3e19dc212b45370f8a9a9fef9ebb9d88d107df2ee86e536e19b84f',upstream_head='d2e263582d4a644013f3ca3719f1b7c39850bb1d',outcomes_examined=False)
 (ROOT/'inputs/seal.json').write_text(json.dumps(seal,indent=2)+'\n');print(json.dumps(seal,indent=2))
if __name__=='__main__':main()
