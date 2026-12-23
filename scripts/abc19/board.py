"""Live experiment comparison. No torch import, no control of the training queue."""
from run import ROOT,OUT,SRC,RUNS,PLAN,START,END,PRE,records,read,write,sha,atomic,base,active,log
from scripts.a10_curve import store_csv, add_paired, SEEDS
from pathlib import Path
import json,sys,math,datetime,time,statistics
import numpy as np

cache={}
fields=('steps','update','ema_steps','pre_step','seconds','active_s','trained_rows','kick_pi','kick_v','kick_factor',
        'mean_kick_pi','weight_sd','choice_count','mean_teacher_gap','kick_kl','weighted_policy_kl','kick_v_mse',
        'approx_kl','kl_stop','grad_norm','entropy','lr_scale','learn_s','collect_s','gpu_alloc_retries')
online=('mean_kick_pi','weight_sd','mean_teacher_gap','kick_kl','weighted_policy_kl','kick_v_mse','approx_kl',
        'entropy','kl_stop','grad_norm','lr_scale','learn_s','low_pct')


def train(g,cfg):
    path=RUNS[g]
    j=PRE
    data=[]
    total=[0]*5
    for i,x in enumerate(records(path/'train.jsonl'),1):
        r={k:x[k] for k in fields}
        assert all(math.isfinite(z) for z in r.values())
        assert x['steps']==START+i*base.ROWS and x['pre_step']==j and x['ema_steps']==j+x['minibatches']
        assert (x['kick_pi'],x['kick_v'],x['kick_factor'])==(cfg['pi'],.5,1.) and x['mix']=={'10':1.0}
        assert x['trained_rows']>0 and x['choice_count']>0 and sum(x['gap_hist'])==round(x['choice_count'])
        if g!='B':assert abs(x['mean_kick_pi']-cfg['pi'])<1e-4
        j=x['ema_steps']
        for k,n in enumerate(x['gap_hist']):
            r['bin'+str(k)]=n
            total[k]+=n
        r['low_pct']=100*sum(x['gap_hist'][:4])/x['choice_count']
        data.append(dict(group=g,**r))
    end=OUT/(g+'.done.json')
    last=data[-1]['steps'] if data else START
    avg=lambda k:statistics.mean(z[k] for z in data) if data else None
    count=sum(total)
    weighted=lambda k:sum(z[k]*z['choice_count'] for z in data)/count if count else None
    wall=read(end)['wall_s'] if end.exists() else None
    elapsed=data[-1]['seconds'] if data else None
    summary=dict(group=g,mode=cfg['mode'],pi=cfg['pi'],steps=last,updates=len(data),opt=j,
             done=end.exists(),running=active(path),paused=(path/'DRAIN').exists(),
             wall_s=wall,learn_time_s=elapsed,net_sps=round((last-START)/elapsed,1) if elapsed else None,
             effective_sps=round(sum(r['trained_rows'] for r in data)/elapsed,1) if elapsed else None,
             kl_stops=sum(r['kl_stop'] for r in data),retries=max([z['gpu_alloc_retries'] for z in data] or [0]),
             choices=count,mean_weight=weighted('mean_kick_pi'),mean_gap=weighted('mean_teacher_gap'),
             ppo_kl=avg('approx_kl'),entropy=avg('entropy'),teacher_kl=avg('kick_kl'),teacher_mse=avg('kick_v_mse'),
             **{'bin'+str(i):v for i,v in enumerate(total)})
    plots=[]
    for i in range(5,len(data)+5,5):
        b=data[max(0,min(i,len(data))-20):i]
        plots.append(dict(steps=b[-1]['steps'],**{k:round(statistics.mean(r[k] for r in b),7) for k in online}))
    return summary,plots,data


def paired(a,b,mark):
    k=(a['sha256'],b['sha256'])
    if k not in cache:
        x,y=a['wins_by_seed'],b['wins_by_seed']
        assert len(x)==len(y)==512
        d=np.array(y)-np.array(x)
        r=dict(mark=mark,comparison=b['key'][0]+'-'+a['key'][0],both=sum(i*j for i,j in zip(x,y)),
               neither=sum((1-i)*(1-j) for i,j in zip(x,y)))
        add_paired(r,y,x)
        rng=np.random.default_rng(1587)
        boot=np.concatenate([100*d[rng.integers(512,size=(100,512))].mean(1) for _ in range(100)])
        r['low'],r['high']=map(float,np.quantile(boot,[.025,.975]))
        cache[k]=r
    return cache[k]


def render():
    plan=read(OUT/'plan.json')
    start=read(OUT/'start/result.json')
    teacher=read(OUT/'teacher/result.json')
    info={};logs=[];series={};points={};scores=[];games=[];pairs=[];fixed=[]
    for g in RUNS:
        info[g],series[g],raw=train(g,plan['groups'][g])
        logs.extend(raw)
        points[g]=[start]
        for mark,steps in PLAN.items():
            p=OUT/(g+str(mark))/'result.json'
            if not p.exists():continue
            v=read(p)
            assert v['steps']==steps and v['n']==512 and v['key']==g+str(mark)
            points[g].append(v)
            scores.append(dict(group=g,**{k:v[k] for k in ('mark','steps','wins','n','win_pct','ci_low','ci_high','cuts',
                'avg_floor','act2_pct','act3_pct','win_given_act3_pct','won_teacher_misses','teacher_misses','miss_win_pct',
                'change_pp','new_wins','lost_wins','mcnemar_p','seconds','sha256')}))
            games.extend(dict(group=g,mark=mark,seed=s,won=w,baseline=a,teacher=t) for s,w,a,t in
                zip(SEEDS,v['wins_by_seed'],start['wins_by_seed'],teacher['wins_by_seed'],strict=True))
            if mark in plan['fixed']:
                assert v['state_hash']==start['state_hash']
                fixed.append(dict(group=g,**{k:v[k] for k in ('mark','steps','states','all_n','all_agreement','all_kl',
                    'value_mse','entropy','clear_agreement','close_agreement','clear_kl','close_kl','battle_agreement','other_agreement','fixed_sha')}))
    for n in PLAN:
        avail={g:v for g in RUNS for v in points[g] if v['mark']==n}
        for a,b in ('AB','CB','AC'):
            if a in avail and b in avail:pairs.append(paired(avail[a],avail[b],n))
    for key,data in [('arms',list(info.values())),('training',logs),('eval',scores),('fixed',fixed),('episodes',games),('paired',pairs)]:
        store_csv(OUT/(key+'.csv'),data)
    task=read(OUT/'activity.json')
    done=(OUT/'done.json').exists() and len(scores)==15 and len(pairs)==15 and len(fixed)==9
    doc=dict(when=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),done=done,info=info,
             task=task,calibration=read(OUT/'calibration.json'),teacher=teacher,start=start,points=points,pairs=pairs,
             evaluations=len(scores),diagnostics=len(fixed),training=len(logs))
    write('summary.json',doc)
    doc['series']=series
    template=Path(__file__).with_name('view.html').read_text(encoding='utf-8-sig')
    atomic(OUT/'index.html',template.replace('/*__ABC__*/',json.dumps(doc,allow_nan=False,separators=(',',':'))))
    log([r['updates'] for r in info.values()],len(scores),len(fixed),len(pairs),done)
    return done


if __name__=='__main__':
    with base.locked(OUT/'board.lock'):
        for _ in range(2400):
            try:
                if render() or '--watch' not in sys.argv:break
            except PermissionError:
                if '--watch' not in sys.argv:raise
            if (OUT/'STOP').exists():break
            time.sleep(36)
