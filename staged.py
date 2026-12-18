"""Run the learning plan serially in WSL, with a per-job development review."""
import os, time, subprocess, sys, json
from pathlib import Path
import numpy as np
from suite import grid, STUDENTS, TEACHERS, summary
from task import splits, signature, CODES
from compare import compare

root = Path("runs")
deadline = float(sys.argv[1])
data = splits()
y = np.array([v for _,v in data['dev']])
models = {**TEACHERS, **STUDENTS}
def review(name, ref):
    p = root/name
    m = json.loads((p/'metrics.json').read_text())
    assert m['sha']==signature() and not m['smoke']
    pred = np.load(p/'dev.npy').argmax(1)
    a = m['dev']
    cm = np.array(a['confusion'])
    np.fill_diagonal(cm,0)
    i,j = np.unravel_index(cm.argmax(),cm.shape)
    print(name, '正确',sum(pred==y), 'F1 %.3f'%a['macro_f1'], '最多混淆',CODES[i],CODES[j],cm[i,j],
          '总秒 %.1f 显存 %.2f'%(m['total_seconds'],m['peak_reserved_GiB']), '预测分布',a['counts'])
    if m['mode']=='cache':
        assert max(a['counts'])<=80 and a['acc']>.2
    if ref:
        compare(root/ref,p)
        before=np.load(root/ref/'dev.npy').argmax(1)
        for tag,mask in [('改对',(before!=y)&(pred==y)),('改错',(before==y)&(pred!=y))]:
            for k in np.flatnonzero(mask)[:1]:
                print(tag,data['dev'][k][0],CODES[before[k]],'→',CODES[pred[k]],'真值',CODES[y[k]])

def job(name,b,mode,ref=None,args=()):
    p=root/name
    if not (p/'metrics.json').exists():
        size=models[b].split('-')[-1][:-1]
        while 'ready '+size+' ' not in Path('logs/resume.log').read_text():
            if time.time()>deadline: sys.exit('timeout')
            time.sleep(4)
        if time.time()>deadline-60: sys.exit('budget')
        env=os.environ.copy()
        if b in STUDENTS: env['HF_HUB_CACHE']=str(Path.home()/'.cache/mdl/hub')
        print(time.ctime(),'启动',name)
        with open('logs/'+name+'.log','w') as f:
            subprocess.run([sys.executable,'-u','run.py',mode,'--model',models[b],'--out',str(p),*args],
                           env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=deadline-time.time())
    review(name,ref)
    summary(root)

for b in ['s06','s17','t8','t4']:
    job(b,b,'cache' if b in TEACHERS else 'dev',args=['--quant'] if b in TEACHERS else [])
print('教师256标签分歧',sum(np.load(root/'t8/answers.npy')[:256]!=np.load(root/'t4/answers.npy')[:256]))
def train(t,b,n,k,seed,pilot=False):
    name=('pilot_' if pilot else '')+f'{t or "ref"}_{b}_{n}_{k}_{seed}'
    ref=b
    if k!='hard': ref=f't8_s06_{n}_hard_11'
    elif t=='t4' and b=='s06': ref='t8_s06_256_hard_11'
    elif b=='s17' and not pilot: ref='t4_s06_256_hard_11' if t=='t4' else 't4_s17_256_hard_11'
    job(name,b,'train',ref,['--n',str(n),'--kind',k,'--steps','8' if pilot else '64','--seed',str(seed)]+(['--teacher',str(root/t)] if t else []))
for b in STUDENTS: train('t8',b,256,'hard',11,True)
subprocess.run([sys.executable,'budget.py'],check=True)
jobs=grid('core','t8')
for idx in [0,1,6,12,2,3,10,4,5,11,7,8,9]: train(*jobs[idx])
