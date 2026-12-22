"""Run from repository root with PYTHONPATH=. . Reads original files only."""
import json,sys,math,zipfile,collections as co,os,re,random
from pathlib import Path as P
from itertools import combinations
import numpy as np
from scipy.stats import binomtest
from src import evaluation as e
from src.validation import visible,rows
from src.training import identity,sha,read,verify_pair,verify_step
from src.phase2_audit import read_view
from src.metrics import score
from src.zero_analysis import classify
from src.prompts import SYSTEM
R=P('outputs/phase4');A=R/'ct-sft-phase4';D=P('outputs/phase3/ct-sft-phase3')
def check(t):
 if not t:raise ValueError('audit failed')
Z=R/'ct-sft-phase4-20261222-162027.zip'
check(sha(Z)=='fe9d131342231cd937e719b6c2b04081931f63bc09074aaa3651d4f72777067c')
with zipfile.ZipFile(Z) as z:
 check(z.testzip()==None and len(z.namelist())==len(set(z.namelist())))
 for it in z.infolist():
  if not it.is_dir():check(z.read(it)==(R/it.filename).read_bytes())
 print('ZIP',sum(not i.is_dir() for i in z.infolist()))
check(sha(R/'Colab_Phase4_Evaluation.ipynb')=='6b39153c5a9a63aae0a288dcf635caa20ddf2f41abd33792a89a91de7c3cb122')
e.adapters(D)
s=read(A/'technical.json')
L=e.lock(A,s)
check(s['config']==e.PIN and L['batch']==4 and all(sha('src/'+k+'.py')==v for k,v in s['code'].items()))
B=read(A/'benchmark.json')
for v,b in B.items():
 for u in b.values():check(identity(u['raw'])==u['digest'])
 print(v,'benchmark diff',sum(x!=y for x,y in zip(b['4']['raw'],b['8']['raw'])),[sum(x.startswith('```') for x in u['raw']) for u in b.values()])
pilot=P('outputs/predictions/pilot_v11')
cfg=read(pilot/'configuration.json')
tok=e.tokenizer()
check(cfg['system']==SYSTEM and cfg['template']==tok.chat_template and cfg['revision']==e.C['revision'])
print('pilot versions',cfg.get('versions'),cfg['source'])
pv=list(rows('data/processed/pilot_validation.jsonl'))
pr=list(rows(pilot/'pilot_zero_shot.jsonl'))
def rescore(x,text):return score(text,x['gold_evidence_ids'],[m['id'] for m in x['memories']])
for x,r in zip(pv,pr,strict=True):
 check(x['sample_id']==r['sample_id'] and all(r[k]==v for k,v in rescore(x,r['raw']).items()))
print('pilot',sum(x['EM'] for x in pr),sum(x['invalid_json'] for x in pr),sum(x['raw'].startswith('```') for x in pr))
bp=read(e.BENCH);check(sha(e.BENCH)==e.C['benchmark'])
for x,r in zip(pv,pr):
 if visible(x) in bp: print('pilot repeat',x['sample_id'],r['raw'][:60],B['zero_shot']['4']['raw'][bp.index(visible(x))][:60])
def stats(a,b,groups):
 delta=np.array([y['EM']-x['EM'] for x,y in zip(a,b)])
 wins=int(sum(delta==1));loss=int(sum(delta==-1))
 print('both,ctonly,stdonly,neither',sum(x['EM'] for x in a)-loss,wins,loss,len(a)-sum(y['EM'] for y in b)-loss,'p',binomtest(wins,wins+loss,.5).pvalue)
 for g in [list(range(len(delta))),groups]:
  u,i=np.unique(g,return_inverse=True);n=len(u);num=np.bincount(i,weights=delta);den=np.bincount(i)
  rng=np.random.default_rng(42);ds=[]
  for _ in range(100):
   k=rng.integers(0,n,(500,n));ds.extend(num[k].sum(1)/den[k].sum(1))
  print('groups',n,'CI',np.percentile(ds,[2.5,97.5]))
vm={x['id']:x for x in rows('data/raw/validmem/cases.jsonl')}
for name,target in [('tempreason',1000),('validmem',466)]:
 m,data=e.dataset(name);data=data[:target];by={}
 for v in e.MODELS:
  f=A/name/v;run=read(f/'run.json')
  check(run==dict(lock=identity(L),variant=v,dataset=name,manifest=e.C['datasets'][name]['sha256'],weights=e.C['adapters'].get(v,e.C['revision'])))
  a=[];bs=list(e.segments(m['limits'],4,target));check(len(bs)==len(list((f/'batches').glob('*.json'))))
  for i,end in bs:
   q=read(f/'batches'/f'{i:05}.json');dig=q.pop('digest');check(identity(q)==dig)
   e.check_part(q,m['ids'][i:end],identity(run))
   a.extend(e.record(x,t,q['ms']) for x,t in zip(data[i:end],q['raw'],strict=True))
   if end in m['limits']:
    dest=f/str(end);check(a==list(rows(dest/'predictions.jsonl')))
    r=dict(scope='full' if end==len(m['ids']) else 'subset',n=end,total=len(m['ids']),full_coverage=end/len(m['ids']),correct=sum(x['EM'] for x in a),**e.summarize(a))
    if 'english' in m:
     en=[x for x in a if x['sample_id'] in m['english']];r['english']=dict(n=len(en),**e.summarize(en))
    check(r==read(dest/'metrics.json'))
  by[v]=a
  print(name,v,r)
  if v=='zero_shot':
   diag=[];cnt=co.Counter()
   for x,z in zip(data,a):
    t=z['raw'];match=re.fullmatch(r'```json\n(.*?)\n```',t,re.S)
    cnt['prefix']+=t.startswith('```json');cnt['full fence']+=bool(match)
    if not match and z['invalid_json']:cnt['other '+repr(t[-15:])]+=1
    diag.append(rescore(x,match[1] if match else t))
   print('fences',cnt,'diagnostic',co.Counter(x['error'] for x in diag),sum(x['EM'] for x in diag),np.mean([x['F1'] for x in diag]))
   continue
  print('outcomes',co.Counter(classify(x['valid'],set(x['predicted_ids']),set(x['gold_ids'])) for x in a))
  print('card',co.Counter(len(x['predicted_ids']) for x in a),sum(len(x['predicted_ids']) for x in a))
  for fn in [lambda x:len(x['gold_evidence_ids']),lambda x:x['boundary'] if name=='tempreason' else vm[x['sample_id']]['part']]:
   for k in sorted(set(map(fn,data))):
    sub=[z for z,x in zip(a,data) if fn(x)==k]
    print(k,len(sub),sum(x['EM'] for x in sub),round(np.mean([x['F1'] for x in sub]),4),sum(not x['predicted_ids'] and x['valid'] for x in sub),sum(len(x['predicted_ids'])>1 for x in sub))
  if name=='validmem':
   for key in ['superseded_decoys','expired_decoys','irrelevant_decoys']:
    pairs=[(set(vm[x['sample_id']][key]),{x['reverse'][i] for i in z['predicted_ids']}) for z,x in zip(a,data)]
    print(key,sum(bool(y) for y,p in pairs),sum(bool(y&p) for y,p in pairs))
 for win in [1,-1]:
  for x,y,z in zip(data,by['standard'],by['ct']):
   if z['EM']-y['EM']==win:
    print('case',x['sample_id'],y['gold_ids'],y['predicted_ids'],z['predicted_ids']);break
 stats(by['standard'],by['ct'],[x['group_id'] for x in data])
# Full split comparisons including provenance from all distractors.
from src.training import frozen
paths=frozen()
paths.update(train=P('data/processed/tempreason_train.jsonl'),test=P('data/processed/tempreason_test.jsonl'),external=P('data/processed/validmem_external_test.jsonl'))
check(sha(paths['train'])==read(P('outputs/results/phase2_provenance.json'))['config']['source_sha256']['train'])
from src.preprocessing import MONTH
keys='id parent group entity query masked context public unordered fact'.split()
def norm(t):return ' '.join(t.casefold().split())
def fp(v):return identity(v)[:32]
def inventory(p):
 out={k:set() for k in keys}
 for x in rows(p):
  v=visible(x);q=norm(v['query']);sid=x['sample_id']
  fs=x.get('audit',{}).get('facts',[])
  gs={f['group'] for f in fs}|{x['group_id']}
  out['id'].add(sid);out['parent'].update({f['parent'] for f in fs} or {sid})
  out['group'].update(gs);out['entity'].update(k.split('_')[1] for k in gs if k.startswith('L2_'))
  out['query'].add(q);out['masked'].add(norm(re.sub(r'Day [0-9]+|'+MONTH,'@',v['query'])))
  ctx=sorted(norm(m['text']) for m in v['memories'])
  out['context'].add(fp(ctx));out['fact'].update(fp(t) for t in ctx)
  out['public'].add(fp(v));out['unordered'].add(fp([q,ctx]))
 print(p,len(out['id']),len(out['public']),len(out['unordered']))
 return out
parts={k:inventory(paths[k]) for k in ['train','common','standard','ct','paraphrase','original','challenge','test','external']}
for i,j in combinations(parts,2):
 print('intersection',i,j,{k:len(parts[i][k]&parts[j][k]) for k in keys if not parts[i][k].isdisjoint(parts[j][k])})
for k in ['common','standard','ct','paraphrase','challenge']:
 check(parts[k]['parent']<=parts['original' if k=='challenge' else 'train']['id'])
# Compare synthetic form with time and identity removed. No model queries.
def shape(x):
 t=x['audit'];q=t['q']
 return (t['format'],tuple(sorted((f['kind'],f['group']==t['group']) for f in t['facts']))),tuple(sorted((f['kind'],f['group']==t['group'],int(np.sign(f['start']-q)),2 if f['end']==None else int(np.sign(f['end']-q))) for f in t['facts']))
xs=list(rows(paths['challenge']))
check([x['sample_id'] for x in xs]==read(paths['phase2_challenge_validation_manifest'])['ids'])
for k in ['standard','ct']:
 shapes=set(shape(x) for x in rows(paths[k]))
 print('shape',k,sum(shape(x)[0] in {s[0] for s in shapes} for x in xs),sum(shape(x) in shapes for x in xs))
print('challenge',co.Counter(x['scenario_type'] for x in xs),co.Counter(len(x['gold_evidence_ids']) for x in xs),co.Counter(len(x['memories']) for x in xs),co.Counter(x['time_format'] for x in xs))
pairs=co.defaultdict(list)
for x in xs:
 gold,foreign=read_view(visible(x));check(gold==set(x['gold_evidence_ids']) and len(foreign)==1)
 pairs[x['pair_id']].append(x)
for pair in pairs.values():
 a,b=sorted(pair,key=lambda x:x['augmentation_type']!='common');verify_pair(a,b)
print('fixed',sum(x['gold_evidence_ids']==['M1'] for x in xs),'latest',sum(set(e.latest(visible(x))[0])==set(x['gold_evidence_ids']) for x in xs))
print('positions',co.Counter(i for x in xs for i in x['gold_evidence_ids']))
print('pilot challenge',len({x['group_id'] for x in pv}&parts['challenge']['group']))
for v in ['standard','ct']:
 for step in [375,750]:
  p=D/v;rid=identity(read(p/'run.json'));meta=verify_step(p/f'step-{step:04}',rid,step)
  z=p/f'validation-{step}'/'challenge'
  key=identity([meta,'challenge',sha(paths['challenge'])])
  check(read(z/'identity.json')==dict(run=key,batch_size=4,ids=[x['sample_id'] for x in xs]))
  rr=[]
  for i in range(0,1000,4):
   q=read(z/f'batch-{i:05}.json')
   check(q['digest']==identity(q['raw']) and q['run']==key and q['ids']==[x['sample_id'] for x in xs[i:i+4]])
   for x,t in zip(xs[i:i+4],q['raw'],strict=True):
    r=rescore(x,t);rr.append(dict(sample_id=x['sample_id'],latency_ms=q['latency_ms'],fallback=False,**r))
    if not r['EM']:print('challenge error',x['sample_id'],x['scenario_type'],x['time_format'],x['audit']['method'],r)
  check(rr==list(rows(z/'predictions.jsonl')))
  by={r['sample_id']:r for r in rr}
  for method in ['TQP','CCP']:
   ps=[pair for pair in pairs.values() if pair[0]['audit']['method']==method]
   print(v,step,method,len(ps),sum(all(by[x['sample_id']]['EM'] for x in pair) for pair in ps))
print('END')
