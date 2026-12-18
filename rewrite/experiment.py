"""Independent LoRA training and greedy JSON prediction."""
import json, time, hashlib, sys
import torch
import numpy as np
from transformers import set_seed
from peft import LoraConfig, PeftModel, get_peft_model
from run import load_model, sync, batches, score, encode
from task import LABELS, ROOT, splits, signature
from .prepare import R,D,read,save
from .data import validate_rows

BASE=ROOT/'runs_blackbox/bb_hard'
CONFIG=json.loads((BASE/'metrics.json').read_text())
FIELDS={'e2':['rewrite'],'e3':['intent','rewrite'],'e4':['rewrite','intent'],'e1_gen':['intent']}
INTENTS=list(LABELS)

def target(row,mode):
    return json.dumps({k:row[k] for k in FIELDS[mode]},separators=(',',':'),ensure_ascii=False)

def unique(pairs):
    if len(dict(pairs))!=len(pairs):
        raise ValueError
    return dict(pairs)

def parse(text,mode):
    try:
        r=json.loads(text,object_pairs_hook=unique)
        if not isinstance(r,dict) or set(r)!=set(FIELDS[mode]):
            return {}
        if any(not isinstance(v,str) or not v.strip() for v in r.values()):
            return {}
        if 'intent' in r and r['intent'] not in LABELS:
            return {}
        return r
    except ValueError:
        return {}

def prompt(q,mode):
    fields=FIELDS[mode]
    text='Return only a JSON object with string fields in this order: '+', '.join(fields)+'.\n'
    if 'intent' in fields:
        text+='Choose one intent:\n'+''.join(f'{k}: {v}\n' for k,v in LABELS.items())
    if 'rewrite' in fields:
        text+=('Rewrite the customer message in clear, concise, grammatical English. '
               'Fix spelling and punctuation. Keep all facts, requests, uncertainty, '
               'negation, amounts and times. Never answer or infer missing details.\n')
    return text+'Customer message: '+q

def ids(tok,q,mode):
    return tok.apply_chat_template([dict(role='user',content=prompt(q,mode))],
        add_generation_prompt=True,enable_thinking=False,tokenize=True)

def pair(tok,row,mode):
    x=ids(tok,row['query'],mode)
    y=tok.encode(target(row,mode),add_special_tokens=False)+[tok.eos_token_id]
    return x+y,[-100]*len(x)+y

def base():
    tok,m=load_model(CONFIG['model'],'cuda',False)
    assert m.config._commit_hash==CONFIG['revision'] and CONFIG['sha']==signature()
    return tok,m

def pad(seq,value):
    return torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in seq],
        batch_first=True,padding_value=value).cuda()

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def train(mode,smoke=False):
    out=R/(mode+('_pilot' if smoke else ''))
    out.mkdir(exist_ok=False)
    data=read(D/'train.jsonl')
    manifest=json.loads((D/'manifest.json').read_text())
    assert manifest['sha']==signature() and manifest['hash']==digest(D/'train.jsonl')
    validate_rows(data,[q for q,_ in splits()['pool'][:256]])
    set_seed(11)
    torch.set_num_threads(4)
    tok,m=base()
    examples=[pair(tok,r,mode) for r in data]
    net=get_peft_model(m,LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,
        lora_dropout=.05,target_modules=['q_proj','v_proj']))
    net.enable_input_require_grads()
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    net.train()
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=2e-4,weight_decay=.01)
    log=[]
    steps=8 if smoke else 64
    for step,idx in enumerate(batches(256,steps,11)):
        if smoke and step==0:
            idx=sorted(range(256),key=lambda k:-len(examples[k][0]))[:16]
        start=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        count=sum(t!=-100 for k in idx for t in examples[k][1])
        loss_sum=0
        for j in range(0,16,2):
            xs,ys=zip(*(examples[k] for k in idx[j:j+2]))
            x=pad(xs,tok.pad_token_id)
            y=pad(ys,-100)
            active=y[:,1:]!=-100
            hidden=m.model(input_ids=x,attention_mask=x.ne(tok.pad_token_id),use_cache=False).last_hidden_state
            logits=m.get_output_embeddings()(hidden[:,:-1][active])
            loss=torch.nn.functional.cross_entropy(logits.float(),y[:,1:][active],reduction='sum')/count
            loss.backward()
            loss_sum+=loss.item()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
        assert norm>0
        opt.step()
        sync()
        log.append(dict(step=step+1,seconds=time.perf_counter()-start,tokens=count,loss=loss_sum,norm=norm))
        if not step or (step+1)%8==0:
            print(mode,log[-1],flush=True)
    if not smoke:
        net.save_pretrained(out)
    (out/'metrics.json').write_text(json.dumps(dict(mode=mode,seed=11,revision=CONFIG['revision'],
        data=manifest['hash'],sha=signature(),log=log,peak=torch.cuda.max_memory_reserved()/2**30),indent=2))

def load(mode):
    tok,m=base()
    tok.padding_side='left'
    return tok,PeftModel.from_pretrained(m,BASE if mode=='e1' else R/mode).eval()

@torch.inference_mode()
def infer(model,queries,mode):
    tok,m=model
    if mode=='e1':
        z=score(m,tok,encode(tok,[(q,None) for q in queries]))
        return [dict(answer=dict(intent=INTENTS[i]),tokens=0) for i in z.argmax(1).tolist()]
    batch=tok.pad(dict(input_ids=[ids(tok,q,mode) for q in queries]),return_tensors='pt',padding=True).to('cuda')
    output=m.generate(**batch,do_sample=False,temperature=None,top_p=None,top_k=None,
        max_new_tokens=128,num_beams=1,use_cache=True,pad_token_id=tok.pad_token_id)
    rows=[]
    for tail in output[:,batch.input_ids.shape[1]:].tolist():
        end=next((i for i,t in enumerate(tail) if t in m.generation_config.eos_token_id),None)
        text=tok.decode(tail[:end],clean_up_tokenization_spaces=False)
        rows.append(dict(raw=text,answer=parse(text,mode) if end is not None else {},
                         tokens=end+1 if end is not None else len(tail),stop='length' if end is None else 'eos'))
    return rows

def frozen():
    files=[BASE/'adapter_model.safetensors',D/'train.jsonl']
    files+=[R/m/'adapter_model.safetensors' for m in ['e2','e3']]
    files+=list((ROOT/'rewrite').glob('*.py'))
    return dict(sha=signature(),files={str(p.relative_to(ROOT)):digest(p) for p in files})

def guard(split):
    if split=='test' and json.loads((R/'frozen.json').read_text())!=frozen():
        raise ValueError('freeze mismatch')
    assert split in ('dev','test')

def predict(mode,split):
    guard(split)
    path=R/mode/(split+'.jsonl')
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    rows=splits()[split]
    out=[]
    if mode=='e1' and split=='dev':
        for i,k in enumerate(np.load(BASE/'dev.npy').argmax(1)):
            out.append(dict(sample_id=i,answer=dict(intent=INTENTS[k])))
    else:
        model=load(mode)
        for j in range(0,len(rows),4):
            for k,item in enumerate(infer(model,[x for x,_ in rows[j:j+4]],mode),j):
                out.append(dict(sample_id=k,**item))
    assert len(out)==len(rows)
    save(path,out)
    print(mode,split,len(out),sum(bool(r['answer']) for r in out),
        sum(r['answer'].get('intent')==INTENTS[y] for r,(_,y) in zip(out,rows)))

if __name__=='__main__':
    cmd,mode,*args=sys.argv[1:]
    if cmd=='predict':
        predict(mode,args[0])
    elif cmd=='freeze':
        with (R/'frozen.json').open('x') as f:
            json.dump(frozen(),f)
    else:
        assert cmd in ('train','pilot')
        train(mode,cmd=='pilot')
