"""CPU-only decision scoring. Raw probabilities, never serialized rounded scores.

Predictions JSONL: {id, probabilities: {question_id: {option_id: probability}}}.
Labels are evaluator-only. This is a local scorer, not Decision Index's scorer.
"""
import argparse,json,math
from pathlib import Path

def read_predictions(path):
 out={}
 for line in Path(path).read_text().splitlines():
  r=json.loads(line)
  if r['id'] in out:raise ValueError('duplicate prediction: '+r['id'])
  out[r['id']]=r['probabilities']
 return out

def options(q):
 return ['false','true'] if q['type']=='noul' else [str(i) for i in range(len(q['criteria']))] if q['type']=='score' else list(q['criteria'])

def evaluate(request_path,label_path,prediction_path):
 req=[json.loads(x) for x in Path(request_path).read_text().splitlines()]
 labels=json.loads(Path(label_path).read_text());pred=read_predictions(prediction_path)
 ids={x['id'] for x in req}
 if set(pred)!=ids or set(labels)!=ids:raise ValueError('missing/extra prediction or label IDs')
 records=[]
 for r in req:
  cid=r['id'];qs=r['record']['questions'];ps=pred[cid];lab=labels[cid]
  if set(ps)!=set(qs):raise ValueError('question IDs differ: '+cid)
  gold=lab.get('gold',lab)
  for qid,q in qs.items():
   keys=options(q);p=ps[qid]
   if set(p)!=set(keys):raise ValueError('option IDs differ: '+cid+'/'+qid)
   if any(type(v) not in (float,int) or not math.isfinite(v) or v<0 or v>1 for v in p.values()):raise ValueError('invalid probability: '+cid)
   if abs(sum(p.values())-1)>1e-5:raise ValueError('not normalized: '+cid)
   raw=gold[qid]
   if isinstance(raw,str):g={k:float(k==raw) for k in keys};truth=raw;kind='rule_label'
   elif 'probabilities' in raw:g=raw['probabilities'];truth=raw.get('label',max(keys,key=g.get));kind='teacher_distribution'
   else:g=raw;truth=max(keys,key=g.get);kind='known_distribution'
   if set(g)!=set(keys) or abs(sum(g.values())-1)>1e-4:raise ValueError('invalid gold distribution')
   # Preserve source rounding but normalize it explicitly for metrics.
   total=sum(g.values());g={k:g[k]/total for k in keys}
   top=max(keys,key=p.get);conf=p[top]
   records.append({'id':cid,'question':qid,'type':q['type'],'label_kind':kind,'category':lab.get('category',lab.get('workflow','probability')),'language':lab.get('language','en' if kind=='teacher_distribution' else cid.rsplit('-',1)[-1]),'correct':int(top==truth) if kind=='rule_label' else int(g[top]==max(g.values())),'recorded_label_agreement':int(top==truth),'gold_maximizer_count':sum(v==max(g.values()) for v in g.values()),'confidence':conf,'target_probability_of_choice':g[top],'squared_distribution_distance':sum((p[k]-g[k])**2 for k in keys),'expected_multiclass_brier':1-2*sum(p[k]*g[k] for k in keys)+sum(p[k]**2 for k in keys),'nll':-sum(g[k]*math.log(max(p[k],1e-12)) for k in keys),'kl_gold_to_prediction':sum(g[k]*math.log(g[k]/max(p[k],1e-12)) for k in keys if g[k]>0),'score_absolute_error':abs(sum(int(k)*p[k] for k in keys)-sum(int(k)*g[k] for k in keys)) if q['type']=='score' else None,'top':top,'truth':truth})
 def summary(rs):
  n=len(rs);ece=0
  for b in range(10):
   bucket=[r for r in rs if min(9,int(r['confidence']*10))==b]
   if bucket:ece+=len(bucket)/n*abs(sum(r['confidence']-r['target_probability_of_choice'] for r in bucket)/len(bucket))
  metrics={k:sum(r[k] for r in rs)/n for k in ['correct','squared_distribution_distance','expected_multiclass_brier','nll','kl_gold_to_prediction']}
  return {'decisions':n,'accuracy_or_gold_maximizer_agreement':metrics.pop('correct'),'ece10_against_target_probability':ece,**metrics}
 return {'schema':'clef.local-evaluation.v1','epsilon':1e-12,'tie_policy':'Prediction chooses first schema option among tied predictions; distribution-target agreement accepts any gold maximizer; upstream recorded-label equality is separately retained per decision.','note':'Task accuracy, teacher agreement and known probability errors are separate. No official leaderboard score or performance claim.','overall':summary(records),'by_type':{v:summary([r for r in records if r['type']==v]) for v in sorted({r['type'] for r in records})},'by_language':{v:summary([r for r in records if r['language']==v]) for v in sorted({r['language'] for r in records})},'by_category':{v:summary([r for r in records if r['category']==v]) for v in sorted({r['category'] for r in records})},'records':records}

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--requests',required=True);a.add_argument('--labels',required=True);a.add_argument('--predictions',required=True);a.add_argument('--output',required=True);x=a.parse_args()
 result=evaluate(x.requests,x.labels,x.predictions)
 with open(x.output,'x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(result['overall'],ensure_ascii=False))
