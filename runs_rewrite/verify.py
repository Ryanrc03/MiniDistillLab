"""Run with PYTHONPATH=. in WSL. Independent post-run integrity audit."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from rewrite.experiment import guard,BASE,ROOT,R,D,digest,read,parse,INTENTS
from rewrite.calibrate import rubric
from rewrite.report import judgments
from task import splits
guard('test')
data=splits()
train=read(D/'train.jsonl')
assert len(train)==256 and digest(D/'train.jsonl')==json.loads((D/'manifest.json').read_text())['hash']
for i,(r,k) in enumerate(zip(train,np.load(ROOT/'runs_blackbox/teacher/answers.npy'),strict=True)):
    assert (i,data['pool'][i][0],INTENTS[k])==(r['sample_id'],r['query'],r['intent'])
files=[ROOT/'run.py',ROOT/'blackbox/teacher.py',ROOT/'task.py',BASE/'adapter_config.json',D/'train.jsonl']
for m in ['e2','e3','e1_gen','e4']:
    meta=json.loads((R/m/'metrics.json').read_text())
    assert meta['data']==digest(D/'train.jsonl') and len(meta['log'])==64
    files.extend([R/m/'adapter_config.json',R/m/'adapter_model.safetensors'])
for split in sys.argv[1:]:
    n=len(data[split])
    results={}
    for m in ['e1','e2','e3']+(['e4','e1_gen'] if split=='dev' else []):
        p=R/m/(split+'.jsonl')
        files.append(p)
        rows=read(p)
        assert [r['sample_id'] for r in rows]==list(range(n))
        for r in rows:
            if m!='e1':
                assert r['stop']=='eos' and r['answer']==parse(r['raw'],m)
        results[m]=[r['answer'].get('rewrite','') for r in rows]
    for a,b in [('e3','e2')]+([('e4','e3'),('e2','copy')] if split=='dev' else []):
        p=R/f'{split}_{a}_{b}_json.jsonl'
        files.append(p)
        votes=read(p)
        assert len(votes)==n*2
        for i,r in enumerate(votes):
            j,flip=divmod(i,2)
            q=data[split][j][0]
            x=results[a][j]
            y=results[b][j] if b!='copy' else q
            assert r['sample_id']==j and r['flip']==flip
            assert r['prompt']==(rubric(q,y,x) if flip else rubric(q,x,y))
    print(split,n,'checked ids, raw predictions and all judge inputs')
    for i,(u,v,w) in enumerate(judgments(split,'e3','e2',n)):
        if u!='Y' or v!='Y':
            q=data[split][i][0]
            print(i,u,v,q,results['e3'][i],results['e2'][i])
for m in ['e1','e2','e3','e1+e2']:
    p=R/f'bench_{m}.json'
    files.append(p)
    assert len(json.loads(p.read_text())['log'])==480
(R/'audit_hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):digest(p) for p in files},indent=2))
