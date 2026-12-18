"""Recompute paired comparisons from local outputs, without loading a model."""
import csv,html,json,sys
from collections import Counter
import numpy as np
from .evaluate import R,entities,resolve,summary,responses,read,INTENTS,splits
from .calibrate import parse as verdict
from .experiment import FIELDS

def agreements(a,b):
    return a if a==b else '?'

def judgments(split,a,b,n):
    votes=read(R/f'{split}_{a}_{b}_json.jsonl')
    assert len(votes)==n*2
    result=[]
    for i in range(n):
        x,y=votes[2*i:2*i+2]
        assert (x['sample_id'],y['sample_id'],x['flip'],y['flip'])==(i,i,0,1)
        u,v,w=verdict(x['response'])
        p,q,r=verdict(y['response'])
        result.append((agreements(u,q),agreements(v,p),resolve(w,r)))
    return result

def bounds(values,idx):
    arr=np.array(values,dtype=float)
    return [round(float(x)*100,2) for x in [arr.mean(),*np.percentile(arr[idx].mean(1),[2.5,97.5])]]

def macro(y,p,idx):
    f=[]
    for k in range(8):
        t=(y==k)[idx]
        s=(p==k)[idx]
        f.append(2*(t&s).sum(1)/(t.sum(1)+s.sum(1)).clip(min=1))
    return np.mean(f,axis=0)

def report(split):
    data=splits()[split]
    n=len(data)
    y=np.array([k for _,k in data])
    rng=np.random.default_rng(11)
    idx=np.concatenate([rng.choice(np.where(y==k)[0],(5000,n//8)) for k in range(8)],axis=1)
    models=['e1','e2','e3']+([m for m in ['e1_gen','e4'] if (R/m/'dev.jsonl').exists()] if split=='dev' else [])
    raw={m:responses(m,split) for m in models}
    a={m:[r['answer'] for r in rs] for m,rs in raw.items()}
    p={m:np.array([INTENTS.index(r['intent']) if 'intent' in r else 8 for r in rows]) for m,rows in a.items() if m!='e2'}
    stats={}
    for m in models:
        stats[m]=dict(valid=sum(map(bool,a[m])))
        if m in FIELDS:
            stats[m]['ordered']=sum(list(r)==FIELDS[m] for r in a[m])
        if m in p:
            stats[m].update(summary(y,p[m]))
    if split=='dev':
        assert stats['e1']['accuracy']==.85 and abs(stats['e1']['macro_f1']-.848824739)<1e-8
    votes=judgments(split,'e3','e2',n)
    votes=[(u,v,w if a['e2'][i] and a['e3'][i] else
            ('A' if a['e3'][i] else ('B' if a['e2'][i] else 'invalid')))
           for i,(u,v,w) in enumerate(votes)]
    def compare(votes,l,r):
        win=[]
        for i,(_,_,w) in enumerate(votes):
            if not a[l][i]:
                w='B' if r=='copy' or a[r][i] else 'invalid'
            elif r!='copy' and not a[r][i]:
                w='A'
            win.append(w)
        return dict(counts=dict(Counter(win)),net=bounds([int(w=='A')-int(w=='B') for w in win],idx))
    stats['e3/e2']=compare(votes,'e3','e2')
    if split=='dev':
        stats['e2/copy']=compare(judgments(split,'e2','copy',n),'e2','copy')
    faith={'e3':[v[0] for v in votes],'e2':[v[1] for v in votes]}
    if 'e4' in models:
        extra=judgments(split,'e4','e3',n)
        stats['e4/e3']=compare(extra,'e4','e3')
        faith['e4']=[v[0] for v in extra]
    details=[dict(id=i,query=q,gold=INTENTS[g],winner=votes[i][2]) for i,(q,g) in enumerate(data)]
    for m in models:
        for i,row in enumerate(a[m]):
            details[i][m]=row or raw[m][i].get('raw','')
    ok={}
    for m,ratings in faith.items():
        ent=[]
        copied=0
        passed=[]
        for i,(q,g) in enumerate(data):
            text=a[m][i].get('rewrite','')
            if not text:
                ratings[i]='N'
            copied+=text==q
            kept,total,added,swap=entities(q,text)
            ent.append((kept,total,added))
            channels=[c for c in ('atm','card','transfer','direct debit') if c in text.lower() and c not in q.lower()]
            details[i][m+'_check']=dict(faith=ratings[i],kept=kept,total=total,added=added,order_change=swap,channels=channels)
            passed.append(ratings[i]=='Y' and kept==total and not added)
        ok[m]=np.array(passed)
        stats[m].update(copy=copied,faith=dict(Counter(ratings)),entities=np.sum(ent,0).tolist(),
            entity_cases=sum(t>0 for _,t,_ in ent))
    for m,c in [('e3','e3'),('e2','e1')]:
        stats[m]['both']=int((ok[m]&(p[c]==y)).sum())
        stats[m]['both_upper']=int(sum(p[c][i]==y[i] and faith[m][i]!='N'
            and row[m+'_check']['kept']==row[m+'_check']['total'] and not row[m+'_check']['added']
            for i,row in enumerate(details)))
    stats['matched']=sum(x.get('rewrite')==z.get('rewrite') and bool(x)
                         for x,z in zip(a['e2'],a['e3']))
    d=(p['e3']==y).astype(int)-(p['e1']==y)
    delta=macro(y,p['e3'],idx)-macro(y,p['e1'],idx)
    stats['paired']=dict(accuracy=bounds(d,idx),wins=int((d>0).sum()),losses=int((d<0).sum()),
        f1_interval=(100*np.percentile(delta,[2.5,97.5])).tolist(),
        faith=bounds((np.array(faith['e3'])=='Y').astype(int)-(np.array(faith['e2'])=='Y'),idx),
        both=bounds((ok['e3']&(p['e3']==y)).astype(int)-(ok['e2']&(p['e1']==y)),idx))
    (R/f'{split}_stats.json').write_text(json.dumps(stats,indent=2))
    return stats,details

def render(splits_to_show):
    page=['''<!doctype html><meta charset="utf-8"><title>MiniDistillLab</title>
    <style>body{max-width:1080px;margin:auto;background:#f4f7f9;color:#12364b;font:16px/1.6 system-ui}
    article{background:white;padding:18px;margin:12px;border-radius:12px}nav{position:sticky;top:0;background:#153949;color:white;padding:16px}small{color:#116757}select{padding:6px}</style>
    <nav>MiniDistillLab · Query Rewrite　<select onchange="document.querySelectorAll('article').forEach(x=>x.hidden=!x.classList.contains(this.value))">''']
    for k in ['全部','dev','test','改对','改错','无效','等义未通过','实体复核','裁判分歧']:
        page.append(f'<option>{k}</option>')
    page.append('</select>　Y 等义 · N 不等义 · ? 未决　A 为 E3，B 为 E2</nav>')
    with (R/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['split','mode','valid','accuracy','macro_f1','copy','faith','entities','both'])
        for split in splits_to_show:
            stats,details=report(split)
            for m,v in stats.items():
                if isinstance(v,dict) and 'valid' in v:
                    w.writerow([split,m]+[v.get(k) for k in ('valid','accuracy','macro_f1','copy','faith','entities','both')])
            for r in details:
                tags=['全部',split]
                gold=r['gold']
                before=r['e1']['intent']==gold
                after=isinstance(r['e3'],dict) and r['e3']['intent']==gold
                if before!=after:
                    tags.append('改对' if after else '改错')
                if r['winner']=='?':
                    tags.append('裁判分歧')
                body=[f"<b>{split} #{r['id']} · {gold}</b>　E1 {r['e1']['intent']}<p>{html.escape(r['query'])}</p>"]
                for m in ('e2','e3','e4'):
                    if m not in r:
                        continue
                    item=r[m]
                    if not isinstance(item,dict):
                        tags.append('无效')
                    c=r[m+'_check']
                    if c['total'] or c['added'] or c['channels']:
                        tags.append('实体复核')
                    if c['faith']!='Y':
                        tags.append('等义未通过')
                    body.append(f"<p><b>{m.upper()} · {c['faith']}</b> {html.escape(str(item))}</p>")
                page.append(f"""<article class="{' '.join(tags)}">{''.join(body)}<small>胜者 {r['winner']} · {' / '.join(set(tags[2:]))}</small></article>""")
    (R/'review.html').write_text(''.join(page),encoding='utf8')
if __name__=='__main__':
    render(sys.argv[1:])
