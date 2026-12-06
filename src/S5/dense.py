"""Screen 36 images using the first network; on positive screens test a denser fixed 4-D family."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from orbits import CifarResNet, T, contrast_dirs, official_test, read_csv, solve_constraints

TALL=np.array(list(map(tuple,T))+sorted(set(itertools.product((-5,-3,0,3,5),repeat=4))-set(map(tuple,T))),dtype=np.int16)


def ids_for_panel(s4,labels,panel):
    native=s4/"results/native"
    occupied={int(r["source"]) for name in ("sliding","native") for r in read_csv(native/(name+"_cohorts.csv"))}
    for seed,n,key in (("JWS-degree6",40,"discovery"),("JWS-degree6-confirm",20,"confirmation")):
        chosen=[]
        for y in range(10):
            ids=set(map(int,np.flatnonzero(labels==y)))-occupied
            chosen.extend(sorted(ids,key=lambda i:hashlib.sha256(f"{seed}-{i}".encode()).digest())[:n])
        assert not occupied.intersection(chosen) and len(chosen)==n*10
        if panel==key:
            return sorted(chosen)
        occupied.update(chosen)
    raise ValueError(panel)


def get_images(x):
    dirs=contrast_dirs(x)
    if dirs is None:
        return None,None
    en=np.sum(dirs.astype(np.int64)**2,axis=(1,2,3))
    ns=TALL[((TALL.astype(np.int64)**2) @ en)*1000<=x.size*255**2]
    assert np.array_equal(ns[:36],T) and len(set(map(tuple,ns)))==len(ns)
    data=(x.astype(np.int16)[None]+(ns @ dirs.reshape(4,-1)).reshape(-1,*x.shape))
    assert data.min()>=0 and data.max()<=255
    return ns,data.astype(np.uint8)


def phi(s,k):
    monos=[idx for p in range(k+1) for idx in itertools.combinations_with_replacement(range(4),p)]
    return np.column_stack([s[:,idx].astype(np.int64).prod(axis=1) for idx in monos])


def batches(model,images):
    return np.concatenate([model(images[k:k+48]) for k in range(0,len(images),48)])


def result(s,logits):
    win=logits.argmax(1)
    if len(set(win))==1:
        return "constant",[]
    witnesses=[]
    for degree in (3,4):
        feasible,w=solve_constraints(phi(s,degree),win,degree)
        witnesses.append(w)
        if feasible:
            return ("cubic_fits" if degree==3 else "exactly_four"),witnesses
    return "above_four",witnesses


def main(args):
    out=args.out/"dense"/args.panel/args.model
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(args.threads)
    if args.panel=="external":
        imgs=np.load(args.inputs/"cifar10.1_v6_data.npy")
        labels=np.load(args.inputs/"cifar10.1_v6_labels.npy")
        assert imgs.shape==(2000,32,32,3) and labels.shape==(2000,)
        ixs=[]
        for y in range(10):
            ids=map(int,np.flatnonzero(labels==y))
            ixs.extend(sorted(ids,key=lambda i:hashlib.sha256(f"JWS-degree6-10.1-v6-{i}".encode()).digest())[:20])
        ixs=sorted(ixs)
        assert len(set(ixs))==200
        orig,y0=official_test(args.inputs)
        old={hashlib.sha256(orig[i].tobytes()).digest() for p in ("discovery","confirmation") for i in ids_for_panel(args.s4,y0,p)}
        assert not any(hashlib.sha256(imgs[i].tobytes()).digest() in old for i in ixs)
    else:
        imgs,labels=official_test(args.inputs)
        ixs=ids_for_panel(args.s4,labels,args.panel)
    size=int(args.model[3:])
    double=CifarResNet(args.inputs/f"resnet{size}.th",(size-2)//6)
    single=CifarResNet(args.inputs/f"resnet{size}.th",(size-2)//6,torch.float32)
    if args.model=="net20" and args.panel=="discovery":
        initial={int(r["source"]):r["status"] not in ("constant","ineligible") for r in read_csv(args.out/"fresh_net20.csv")}
        assert sorted(initial)==ixs
    elif args.model=="net56":
        initial={int(r["source"]):bool(int(r["screen"])) for r in read_csv(args.out/"dense"/args.panel/"net20"/"summary.csv")}
        assert sorted(initial)==ixs
    else:
        initial={}
    rows=[]
    for i in ixs:
        file=out/(str(i)+".json")
        if file.is_file():
            rows.append(json.loads(file.read_text())["summary"])
            continue
        row=dict(source=i,truth=int(labels[i]),screen=0,grid=0,status="unscreened",max_precision_difference="",
                 min_topgap="",n_labels="",same_winners_double="",true_wins="",proof_min_gap="")
        witness=[]
        if i not in initial or initial[i]:
            s,images=get_images(imgs[i])
            if s is None:
                row["status"]="ineligible"
            else:
                selected=initial[i] if i in initial else len(set(double(images[:36]).argmax(1)))>1
                if selected:
                    quick=batches(single,images)
                    gap=np.diff(np.sort(quick,axis=1)[:,-2:],axis=1).ravel()
                    assert np.all(gap>0)
                    win=quick.argmax(1)
                    state,witness=result(s,quick)
                    min_proof=""
                    if state in ("exactly_four","above_four"):
                        # Recompute every winning label in FP64, and require the rational impossibility
                        # witness found in FP32 to refer to the identical decision pattern.
                        other=batches(double,images)
                        agree=np.array_equal(win,other.argmax(1))
                        if not agree:
                            raise ArithmeticError(f"unresolved cross-precision labels at source {i}")
                        row["max_precision_difference"]=float(abs(quick-other).max())
                        row["same_winners_double"]=1
                        unit=np.unique(np.array(witness[0]["rows"])//(len(set(win))-1))
                        min_proof=float(min(gap[unit].min(),np.diff(np.sort(other[unit],axis=1)[:,-2:],axis=1).min()))
                        np.savez_compressed(out/(str(i)+"_higher.npz"),s=s,fp32=quick,fp64=other)
                    else:
                        np.savez_compressed(out/(str(i)+"_fit.npz"),s=s,winners=win)
                    row.update(screen=1,grid=len(s),status=state,min_topgap=float(gap.min()),n_labels=len(set(win)),
                               true_wins=int((win==labels[i]).sum()),proof_min_gap=min_proof)
        file.write_text(json.dumps({"summary":row,"witness":witness},separators=(",",":")),encoding="utf-8")
        rows.append(row)
        if len(rows)%100==0:
            print(args.panel,args.model,len(rows),"screened",sum(r["screen"] for r in rows),flush=True)
    with (out/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    print(args.panel,args.model,{k:sum(r["status"]==k for r in rows) for k in {r["status"] for r in rows}},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s4",type=Path)
    parser.add_argument("inputs",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("panel",choices=["discovery","confirmation","external"])
    parser.add_argument("model",choices=["net20","net56"])
    parser.add_argument("--threads",type=int,default=3)
    main(parser.parse_args())
