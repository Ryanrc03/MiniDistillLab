import hashlib,json,time
from . import collect as c
from .data import RULES
from task import ROOT,LABELS,splits,signature

R=ROOT/'runs_rewrite'
D=R/'teacher_final'
V2="""Edit this customer message into natural, concise, grammatically complete English.
Correct awkward wording, spelling and punctuation. End every question with a question mark.
Keep explicit calls for help, all requests, uncertainty, negation, times, numbers, currencies
and their roles. Preserve the speaker's perspective and regional spelling. Remove repetition.
Do not answer or add any facts. Leave ambiguities unresolved. Keep good sentences unchanged.
Output only the edited message, without quotes or commentary.
Message:
"""
def read(p):
    return [json.loads(x) for x in p.read_text().splitlines()]

def save(p,rows):
    with p.open('x') as f:
        for r in rows:
            print(json.dumps(r),file=f)

def check(rows,queries,intents,version):
    for i,r in enumerate(rows):
        if (r['sample_id'],r['query'],r['intent'],r['version'])!=(i,queries[i],intents[i],version):
            raise ValueError(i)

def wait(name):
    for _ in range(3600):
        if (D/name).exists():
            return (D/name).read_text().strip()
        time.sleep(1)
    raise TimeoutError(name)

def prepare(api):
    D.mkdir(exist_ok=True)
    q=[x for x,_ in splits()['pool'][:256]]
    labels=c.load_labels(c.CACHE)
    intents=[list(LABELS)[i] for i in labels]
    def fill(path,rules,n,initial):
        version=hashlib.sha256(rules.encode()).hexdigest()
        c.teacher_prompt=lambda x:rules+x
        if not path.exists():
            save(path,[dict(r,version=version) for r in initial])
        rows=read(path)
        check(rows,q,intents,version)
        with path.open('a') as f:
            for j in range(len(rows),n,4):
                start=time.monotonic()
                for i,item in enumerate(c.generate(api,q[j:j+4]),j):
                    row=dict(c.make_row(i,q[i],labels[i],item['response'].strip()),
                             **item,version=version,batch_seconds=time.monotonic()-start)
                    print(json.dumps(row),file=f,flush=True)
                    rows.append(row)
        check(rows,q,intents,version)
        return rows
    v2=fill(D/'v2.jsonl',V2,16,[])
    print('V2 ready')
    choice=wait('choice.txt')
    assert choice in ('v1','v2')
    rows=fill(D/'attempts.jsonl',V2 if choice=='v2' else RULES,256,
              v2 if choice=='v2' else read(R/'teacher/preview.jsonl'))
    print('256 ready')
    fixes=json.loads(wait('fix.json'))
    for k,rule in fixes.items():
        i=int(k)
        c.teacher_prompt=lambda x: V2.replace('Message:\n',rule+'\nMessage:\n')+x
        item=c.generate(api,[q[i]])[0]
        rows[i]=dict(c.make_row(i,q[i],labels[i],item['response'].strip()),**item,repair=rule)
    save(D/'reviewed.jsonl',rows)
    assert all(r.get('stop','eos')=='eos' for r in rows)
    c.validate_rows(rows,q)
    save(D/'train.jsonl',[{k:r[k] for k in ('sample_id','query','intent','rewrite')} for r in rows])
    (D/'manifest.json').write_text(json.dumps(dict(sha=signature(),choice=choice,fixes=fixes,
        revision=c.REVISION,hash=hashlib.sha256((D/'train.jsonl').read_bytes()).hexdigest())))
if __name__=='__main__':
    prepare(c.TextTeacher())
