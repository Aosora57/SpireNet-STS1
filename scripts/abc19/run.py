"""Prepare, train and audit three bounded, independent AMD A10 arms."""
import sys
import os
import gc
import subprocess
import json
import time
import datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
os.environ["SPIRE_PUBLIC_GPUS"] = "0"
import training19 as base
import amd19
from scripts.a10_curve import schedule, sha, read, atomic, records, panel, active

OUT = ROOT / "results/abc_1b_1050"
SRC = ROOT / "checkpoints/a10_860a_to_1b"
RUNS = {g:SRC.parent / ("a10_1b_1050_" + g.lower()) for g in "ABC"}
START, GOAL, PRE = 1000038400, 1050000000, 125315
PLAN = {r["target"]//1000000:r["actual"] for r in schedule(START, GOAL, 3666.8)}
END = PLAN[1050]
GPU = ROOT / ".venv19/Scripts/python.exe"


def log(*a):
    print(datetime.datetime.now().astimezone().isoformat(timespec="seconds"), *a, flush=True)


def write(name, obj):
    atomic(OUT / name, json.dumps(obj, indent=2, allow_nan=False))


def equal(a, b):
    import torch
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if torch.is_tensor(a):
        return torch.equal(a,b)
    return a == b


def prepare():
    from calibrate import torch, SOURCE_SHA, TEACHER_SHA, POLICY_SHA, TEACHER
    import numpy as np
    torch.set_num_threads(1)
    assert not (OUT/"plan.json").exists() and not any(p.exists() for p in RUNS.values())
    cal = read(OUT/"calibration.json")
    assert sha(OUT/"calibration_gaps.npy") == cal["gaps_sha"]
    assert cal["source"] == POLICY_SHA and cal["teacher"] == TEACHER_SHA
    c = float(np.mean(.75 + .75*np.minimum(np.load(OUT/"calibration_gaps.npy")/.2,1)))
    assert c == cal["kick_c"] and .75 < c < 1.5
    steps = (END-START)//base.ROWS
    assert steps == 642
    manifest = dict(source=SOURCE_SHA, teacher=TEACHER_SHA, policy=POLICY_SHA,
        start=START, end=END, updates=steps, pre=PRE, plan=PLAN, fixed=[1020,1040,1050],
        primary="B-A at 1050M", secondary=["B-C", "C-A"], groups={})
    ref = read(ROOT/"results/a10_860a_to_1b/plan.json")["recipe"]
    ref[ref.index("--updates")+1] = str(steps)
    with base.locked(SRC.parent/"amd19-gpu0.lock"), base.locked(SRC/"training.lock"):
        base.assets()
        assert sha(SRC/"latest.pt")==SOURCE_SHA and sha(TEACHER)==TEACHER_SHA
        assert (SRC/"DRAIN").exists() and not (SRC/"KICK_RELEASE").exists()
        assert amd19.read_state(SRC/"latest.pt",SRC.name)==(12850,PRE,True)
        ck=base.inspect(SRC/"latest.pt")
        assert ck["samples"]==START and ck["kick_release"] is None and ck["args"]["seed"]==432
        for g,p in RUNS.items():
            pi=c if g=="C" else 1.5
            mode="adaptive" if g=="B" else "fixed"
            opts=SimpleNamespace(run="COPY",updates=steps,micro=384,allocator_mib=8192,
                fine_buckets=True,amd_attention=False,amd_fusion=True,teacher_cache=True,bf16_cache=True,
                bf16_bootstrap=True,bucket_actor=True,a10_curve=True,publish_after=2,kick_pi=pi,confidence_mode=mode)
            recipe=amd19.amd_recipe(opts,"COPY/latest.pt")
            normalized=recipe.copy()
            i=normalized.index("--confidence-mode")
            del normalized[i:i+2]
            normalized[normalized.index("--kick-pi")+1]="1.5"
            assert normalized==ref
            p.mkdir()
            ck["args"]["run"]=p.name
            torch.save(ck,p/"initial.tmp")
            copied=base.inspect(p/"initial.tmp")
            assert equal(ck,copied)
            del copied
            gc.collect()
            (p/"initial.tmp").replace(p/"latest.pt")
            (p/"DRAIN").touch()
            manifest["groups"][g]=dict(run=p.name,mode=mode,pi=pi,initial_sha=sha(p/"latest.pt"),recipe=recipe)
    write("plan.json",manifest)
    log("Identical source except run IDs. C",c,"marks",PLAN)


def guard():
    cfg=read(OUT/"plan.json")
    assert sha(SRC/"latest.pt")==cfg["source"] and (SRC/"DRAIN").exists()
    assert not any((r/"KICK_RELEASE").exists() for r in RUNS.values())
    return cfg


def arm(g):
    import torch
    from measure import measure
    torch.set_float32_matmul_precision("highest")
    p=RUNS[g]
    cfg=guard()["groups"][g]
    step,_,_=amd19.read_state(p/"latest.pt",p.name)
    def hook(path,steps):
        mark=int(path.stem.split("-")[-1])//1000000
        assert PLAN[mark]==steps and not (p/"KICK_RELEASE").exists()
        measure(path,g+str(mark),mark,steps)
        gc.collect()
    for n,s in PLAN.items():
        if s<=step*base.ROWS:
            hook(p/f"curve-{n*1000000:010d}.pt",s)
    if step*base.ROWS>=END:
        return
    sys.argv=["amd19.py","train","--run",p.name,"--target-steps",str(GOAL),"--pause-at-target",
        "--a10-curve","--allocator-mib","8192","--micro","384","--bucket-actor","--bf16-bootstrap",
        "--fine-buckets","--amd-fusion","--teacher-cache","--bf16-cache","--kick-pi",str(cfg["pi"]),
        "--confidence-mode",cfg["mode"]]
    if (p/"DRAIN").exists():
        sys.argv.append("--resume-paused")
    amd19.main(curve_hook=hook)


def validate(g):
    cfg=guard()["groups"][g]
    p=RUNS[g]
    sessions=list(records(p/"amd_sessions.jsonl"))
    assert sessions and (p/"DRAIN").exists() and not active(p)
    assert sessions[0]["pre"]==PRE and sessions[-1]["stop"]*base.ROWS==END and sessions[-1]["paused"]
    rows=list(records(p/"train.jsonl"))
    assert len(rows)==642
    j=PRE
    for i,r in enumerate(rows,1):
        assert r["update"]==12850+i and r["steps"]==START+i*base.ROWS and r["pre_step"]==j
        assert r["kick_factor"]==1 and r["kick_pi"]==cfg["pi"] and r["kick_v"]==.5
        assert r["mix"]=={"10":1.0} and r["micro"]==384 and r["kl_feedback"] and r["physical_cards"]==[0]
        assert sum(r["gap_hist"])==round(r["choice_count"])>0
        assert .74999<=r["mean_kick_pi"]<=1.50001
        j+=r["minibatches"]
        assert j==r["ema_steps"]
    for n,s in PLAN.items():
        folder=OUT/(g+str(n))
        r=read(folder/"result.json")
        v,w,_=panel(folder,sha(p/f"curve-{n*1000000:010d}.pt"),s,base.META["engine"])
        assert w==r["wins_by_seed"] and all(r[k]==x for k,x in v.items())
        if n in (1020,1040,1050):
            assert sha(folder/"fixed.npz")==r["fixed_sha"] and r["all_n"]==11934
    write(g+".done.json",dict(group=g,steps=END,optimizer=j,paused=True,wall_s=sum(z["wall_s"] for z in sessions),
                             sha256=sha(p/"latest.pt"),policy=sha(p/"policy.pt")))
    log("Verified pause and evaluations",g,END,j)


def sequential():
    import ctypes
    for key in ("teacher","start"):
        assert (OUT/key/"result.json").exists()
    wake=ctypes.windll.kernel32.SetThreadExecutionState
    if not wake(0x80000001):
        raise ctypes.WinError()
    try:
        for g,p in RUNS.items():
            if (OUT/"STOP").exists():
                return
            cfg=guard()["groups"][g]
            if (OUT/(g+".done.json")).exists():
                assert (p/"DRAIN").exists() and read(OUT/(g+".done.json"))["sha256"]==sha(p/"latest.pt")
                continue
            if not (p/"train.jsonl").exists():
                assert sha(p/"latest.pt")==cfg["initial_sha"]
            with (OUT/(g+".log")).open("a") as f,(OUT/(g+".err")).open("a") as err:
                child=subprocess.Popen([str(GPU),"-B","-X","utf8","-u",__file__,"arm",g],
                    stdout=f,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
                log("Started",g,child.pid)
                code=child.wait()
            if code:
                raise RuntimeError(f"{g} exited {code}")
            if amd19.tail(p/"train.jsonl")["steps"]<END:
                log("Paused early",g)
                return
            validate(g)
        write("done.json",dict(time=time.time(),paused=True,steps=END))
        log("All arms paused")
    finally:
        wake(0x80000000)


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
    elif sys.argv[1]=="arm":
        arm(sys.argv[2])
    elif sys.argv[1]=="run":
        with base.locked(OUT/"driver.lock"):
            sequential()
