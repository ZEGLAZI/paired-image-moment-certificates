"""Out-of-sample fidelity of label-only cubic and quartic surrogates."""
import argparse
import csv
import hashlib
import itertools
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial.legendre import legvander

from dense import batches
from orbits import CifarResNet, contrast_dirs, official_test, read_csv

def key(s,prefix):
    return hashlib.sha256((prefix+",".join(map(str,s))).encode()).digest()


@lru_cache(maxsize=1)
def ordered():
    return np.array(sorted(itertools.product(range(-5,6),repeat=4),
                           key=lambda s:key(s,"JWS-degree6-audit-")),dtype=np.int16)


def basis(s,d):
    s=s.astype(np.float64)/5
    univ=legvander(s,d)
    orders=[p for p in itertools.product(range(d+1),repeat=4) if sum(p)<=d]
    return np.column_stack([np.prod([univ[:,j,p[j]] for j in range(4)],axis=0) for p in orders])


def predict(scores,labels,train,hold):
    penalty=np.eye(train.shape[1]);penalty[0,0]=0
    best=-1
    for lam in (.1,.001,.00001):
        hits=0
        for f in range(4):
            ids=labels!=f
            x=train[ids]; y=scores[ids]
            coef=np.linalg.solve(x.T @ x+len(x)*lam*penalty,x.T @ y)
            hits+=int(sum((train[~ids] @ coef).argmax(1)==scores[~ids].argmax(1)))
        if hits>best:
            best,choice=hits,lam
    coef=np.linalg.solve(train.T @ train+len(train)*choice*penalty,train.T @ scores)
    return (hold @ coef).argmax(1),choice


def run(s4,inputs,root,panel,name,threads):
    dest=root/"surrogate";dest.mkdir(exist_ok=True)
    torch.set_num_threads(threads)
    k=int(name[3:])
    model=CifarResNet(inputs/f"resnet{k}.th",(k-2)//6,torch.float32)
    if panel=="external":
        images=np.load(inputs/"cifar10.1_v6_data.npy")
    else:
        images=official_test(inputs)[0]
    folder=root/"dense"/panel/name
    output=[];arrays={}
    for row in read_csv(folder/"summary.csv"):
        if row["screen"]!="1":continue
        i=int(row["source"])
        hard=row["status"] in ("exactly_four","above_four")
        with np.load(folder/(str(i)+("_higher.npz" if hard else "_fit.npz"))) as f:
            tr=f["s"]
            win=f["fp32"].argmax(1) if hard else f["winners"]
        dirs=contrast_dirs(images[i])
        en=np.sum(dirs.astype(np.int64)**2,axis=(1,2,3))
        allow=ordered()[((ordered().astype(np.int64)**2) @ en)*1000<=32*32*3*255**2]
        taken=set(map(tuple,tr))|{(0,0,0,0)}
        held=np.array(list(itertools.islice((s for s in allow if tuple(s) not in taken),128)),dtype=np.int16)
        assert len(held)==128 and not taken.intersection(map(tuple,held))
        pixels=images[i].astype(np.int16)[None]+(held @ dirs.reshape(4,-1)).reshape(128,32,32,3)
        assert pixels.min()>=0 and pixels.max()<=255
        truth=batches(model,pixels.astype(np.uint8)).argmax(1)
        labs,classes=np.unique(win,return_inverse=True)
        folds=np.zeros(len(tr),int)
        folds[sorted(range(len(tr)),key=lambda j:key(tr[j],"JWS-degree6-fold-"))]=np.arange(len(tr))%4
        scores=np.eye(len(labs))[classes]
        fields=dict(source=i,panel=panel,model=name,cubic_excluded=int(hard))
        predictions=[]
        for d in (3,4):
            if len(labs)>1:
                pred,lam=predict(scores,folds,basis(tr,d),basis(held,d))
                pred=labs[pred]
            else:
                pred=np.full(128,labs[0]);lam=0.
            fields[f"correct_{d}"]=int(np.sum(pred==truth))
            fields[f"lambda_{d}"]=lam
            predictions.append(pred)
        output.append(fields)
        arrays[str(i)]=np.column_stack((held,truth,*predictions)).astype(np.int16)
    with (dest/(panel+"_"+name+".csv")).open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator="\n")
        wr.writeheader()
        wr.writerows(output)
    np.savez_compressed(dest/(panel+"_"+name+"_held.npz"),**arrays)
    for typ in (0,1):
        diff=np.array([r["correct_4"]-r["correct_3"] for r in output if r["cubic_excluded"]==typ])
        print(panel,name,"excluded",typ,"n",len(diff),"changes",int(diff.sum()),"per source",diff.tolist() if typ else "",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("s4","inputs","root"):parser.add_argument(n,type=Path)
    parser.add_argument("panel",choices=["confirmation","external"])
    parser.add_argument("name",choices=["net20","net56"])
    parser.add_argument("--threads",type=int,default=3)
    args=parser.parse_args()
    run(args.s4,args.inputs,args.root,args.panel,args.name,args.threads)
