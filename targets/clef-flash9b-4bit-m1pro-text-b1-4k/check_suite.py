from pathlib import Path
import json,sys,hashlib,tempfile
sys.path.insert(0,str(Path(__file__).parent));import score
root=Path(__file__).parent/'evaluation';manifest=json.loads((root/'MANIFEST.json').read_text())
for name,h in manifest['files'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h
for group in ['local-dev','local-test','probability','typed-test','length-probes','ordering']:
 req=[json.loads(x) for x in (root/f'{group}.requests.jsonl').read_text().splitlines()];labels=json.loads((root/f'{group}.labels.json').read_text());out=[]
 for r in req:
  assert set(r)=={'id','record'};assert set(r['record'])=={'state','questions'}
  lab=labels[r['id']];g=lab.get('gold',lab);ps={}
  for k,q in r['record']['questions'].items():
   keys=score.options(q);v=g[k];p={x:float(x==v) for x in keys} if isinstance(v,str) else v.get('probabilities',v);z=sum(p.values());ps[k]={x:p[x]/z for x in keys}
  out.append({'id':r['id'],'probabilities':ps})
 with tempfile.TemporaryDirectory() as d:
  pred=Path(d)/'p.jsonl';pred.write_text(''.join(json.dumps(r)+'\n' for r in out));report=score.evaluate(root/f'{group}.requests.jsonl',root/f'{group}.labels.json',pred)
  assert report['overall']['accuracy_or_gold_maximizer_agreement']==1
  assert report['overall']['squared_distribution_distance']<1e-20
  first=next(iter(out[0]['probabilities'].values()));first[next(iter(first))]=float('nan');pred.write_text(''.join(json.dumps(r)+'\n' for r in out))
  try:score.evaluate(root/f'{group}.requests.jsonl',root/f'{group}.labels.json',pred)
  except ValueError:pass
  else:raise AssertionError('NaN accepted')
 print(group,len(req),'cases',report['overall']['decisions'],'decisions; perfect-gold and NaN checks passed')
p=json.loads((root/'length-probes.labels.json').read_text());assert {x['available'] for x in p.values()}=={'true','false'};assert {x['shipping'] for x in p.values()}=={'padded','standard'}
print('PASS coverage, no gold in request, manifests, distribution ties and corruption checks')
