"""Two fresh replays, independent checking and preserved-original comparison."""
from pathlib import Path
import hashlib,json,platform,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parents[1]
def compare(a,b):
 if isinstance(a,dict):assert a.keys()==b.keys();return max([compare(a[k],b[k]) for k in a]+[0])
 if isinstance(a,list):assert len(a)==len(b);return max([compare(x,y) for x,y in zip(a,b)]+[0])
 if isinstance(a,float):d=abs(a-b);assert d<1e-12;return d
 assert a==b;return 0
def main():
 original={n:hashlib.sha256((ROOT/'results'/n).read_bytes()).hexdigest() for n in ['study.json','summary.json']}
 with tempfile.TemporaryDirectory() as t:
  a,b=Path(t)/'a',Path(t)/'b'
  for out in [a,b]:subprocess.run([sys.executable,str(ROOT/'research/study.py'),'--output',str(out)],check=True,stdout=subprocess.DEVNULL)
  for n in original:assert (a/n).read_bytes()==(b/n).read_bytes()
  subprocess.run([sys.executable,str(ROOT/'research/check.py'),'--results',str(a),'--report',str(ROOT/'analysis/fresh-independent-validation.json')],check=True,stdout=subprocess.DEVNULL)
  delta=compare(json.loads((a/'study.json').read_text()),json.loads((ROOT/'results/study.json').read_text()))
  fresh=json.loads((a/'summary.json').read_text());old=json.loads((ROOT/'results/summary.json').read_text())
  for key in ['primary','secondary','controls_vs_source']:assert fresh[key]==old[key]
 assert original=={n:hashlib.sha256((ROOT/'results'/n).read_bytes()).hexdigest() for n in original}
 report=dict(passed=True,python=sys.version,platform=platform.platform(),two_same_environment_replays_byte_identical=True,originals_preserved=True,max_original_vs_fresh_numeric_difference=delta,fresh_outputs_independently_checked=True,scope='Same-environment serialization and cross-environment numerical agreement are separate checks')
 (ROOT/'analysis/fresh-environment.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
