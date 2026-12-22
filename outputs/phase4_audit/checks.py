from pathlib import Path as P
import collections as co,json,hashlib,zipfile
from src.validation import visible,rows
from src.prompts import messages
from src.metrics import score
from src.phase2_audit import read_view
from src.training import sha
d=P('outputs/phase3/ct-sft-phase3')
def j(p):return json.loads(P(p).read_bytes())
for name in ['tempreason_validation','tempreason_train','validmem_external_test']:
 seen={}
 for x in rows('data/processed/'+name+'.jsonl'):
  k=json.dumps(visible(x),sort_keys=True)
  if k in seen:print('same public',name,seen[k],x['sample_id'],x['gold_evidence_ids'])
  seen[k]=x['sample_id'],x['gold_evidence_ids']
vm=list(rows('data/processed/validmem_external_test.jsonl'))
print('VM canonical with days',len({(x['query'],x['reference_time'],tuple(sorted(json.dumps([m['text'],m['time_metadata']],sort_keys=True) for m in x['memories']))) for x in vm}))
def sk(x):
 a=x['audit']
 return tuple(sorted((f['kind'],f['group']==a['group'],f['start']-a['q'],None if f['end']==None else f['end']-a['q']) for f in a['facts']))
xs=list(rows('data/augmented/challenge_validation.jsonl'))
for k in ['standard','ct']:
 shapes={sk(x) for x in rows('data/augmented/'+k+'.jsonl')}
 print('exact relative months',k,sum(sk(x) in shapes for x in xs))
print('parent primary',len({x['parent_sample_id'] for x in xs}))
for v in ['standard','ct']:
 for n in [375,750]:
  r=list(rows(d/v/f'validation-{n}/challenge/predictions.jsonl'))
  print(v,n,'foreign selected',sum(bool(set(read_view(visible(x))[1])&set(y['predicted_ids'])) for x,y in zip(xs,r,strict=True)), 'changed prediction',sum(set(a['predicted_ids'])!=set(b['predicted_ids']) for a,b in zip(r[::2],r[1::2])))
  m=j(d/v/f'validation-{n}/original/metrics.json')
  print('original',m['correct'],m['EM'])
  assert all(a['pair_id']==b['pair_id'] for a,b in zip(xs[::2],xs[1::2]))
for x in xs:
 if x['sample_id']=='validation_00332_common':print(x['query'],[m for m in x['memories'] if m['id'] in x['gold_evidence_ids']])
for k in ['test','train','val']:
 a=list(rows('data/raw/tempreason/'+k+'_l2.json'))
 print(k,len(a))
 if k=='test':test=a;continue
 for fn in [lambda x:x['id'],lambda x:x['id'].rsplit('_',1)[0],lambda x:x['question'].casefold(),lambda x:x['fact_context']]:
  print('test overlap',len(set(map(fn,a))&set(map(fn,test))))
for p in ['outputs/phase4_local/ct-sft-phase4.zip']:
 print('upload',sha(p))
 with zipfile.ZipFile(p) as z:
  assert all(z.read(k)==P(k).read_bytes() for k in z.namelist())
print('verified matching packaged sources')
for f in ['data/processed/validmem_external_test.jsonl','data/processed/tempreason_test.jsonl']:
 for x in rows(f):
  public=visible(x)
  assert list(messages(public))[-1]['content']==json.dumps(public,ensure_ascii=False)
  assert not any(k in public for k in ['audit','sample_id','group_id','gold_evidence_ids','forward','reverse'])
print('public serialization ok')
