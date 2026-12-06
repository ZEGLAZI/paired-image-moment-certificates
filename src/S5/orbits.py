"""Reproduce the finite-image score and strict decision tests. See design.md for fixed endpoints."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import pickle
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import sympy as sp
import torch
import torch.nn.functional as F
from scipy.optimize import linprog

A = sorted(set(itertools.permutations((-5,0,0,5))))
B = sorted(set(itertools.permutations((-4,-3,3,4))))
T = np.array(A+B,dtype=np.int64)
NA = len(A)
assert (NA,len(B))==(12,24)
BAL = np.array([2]*NA+[-1]*len(B),dtype=np.int64)
PP = np.sum(T**4,axis=1)
assert np.array_equal(PP,np.repeat([1250,674],[12,24]))


@lru_cache(maxsize=None)
def basis(deg):
    monos=[idx for k in range(deg+1) for idx in itertools.combinations_with_replacement(range(4),k)]
    matrix=np.column_stack([T[:,idx].prod(axis=1) for idx in monos])
    if deg==3:
        assert matrix.shape==(36,35) and np.all(BAL @ matrix == 0)
    keep=list(sp.Matrix(matrix.tolist()).rref()[1])
    return matrix[:,keep], [monos[k] for k in keep]


def constraints(phi, labels):
    classes=np.unique(labels)
    mapping={int(k):i for i,k in enumerate(classes)}
    rows=[]
    for v,y0 in zip(phi,labels):
        y=mapping[int(y0)]
        for r in range(len(classes)):
            if y==r:
                continue
            mat=np.zeros((len(classes),len(v)),np.int64)
            mat[y]=v
            mat[r]=-v
            rows.append(mat[:-1].ravel())
    return np.stack(rows)


def strict_degree_test(labels, degree):
    phi,_=basis(degree)
    return solve_constraints(phi,labels,degree)


def solve_constraints(phi, labels, degree):
    G=constraints(phi,labels)
    scales=np.maximum(np.max(abs(G),axis=0),1)
    for scale,method,presolve in ((np.ones(G.shape[1]),"highs",True),(scales,"highs-ds",False),
                                 (scales,"highs-ipm",True),(scales,"highs-ipm",False)):
        found=solve_scaled(G,degree,scale,method,presolve)
        if found is not None:
            return found
    raise ArithmeticError("no exact primal or dual witness across solver configurations")


def solve_scaled(G,degree,scale,method,presolve):
    n,d=G.shape
    H=G/scale
    sol=linprog(np.zeros(d),A_ub=-H,b_ub=-np.ones(n),bounds=(None,None),method=method,options={"presolve":presolve})
    if sol.success:
        for factor in (2**10,2**20,2**30,2**45):
            integers=[int(round(x*factor)) for x in sol.x/scale]
            margin=min(G.astype(object) @ np.asarray(integers,dtype=object))
            if margin>0:
                return True,dict(types="primal",degree=degree,coefficients=integers,margin=int(margin))
    alt=linprog(np.zeros(n),A_eq=np.vstack((H.T,np.ones(n))),b_eq=np.r_[np.zeros(d),1],
                bounds=(0,None),method=method,options={"presolve":presolve})
    if not alt.success:
        return None
    for cutoff in (1e-8,1e-10,1e-12,1e-14):
        sel=np.flatnonzero(alt.x>cutoff)
        kernel=sp.Matrix(G[sel].T.tolist()).nullspace()
        if len(kernel)!=1:
            continue
        h=kernel[0]
        if all(v<0 for v in h):
            h=-h
        if all(v>0 for v in h):
            lcm=math.lcm(*(int(v.q) for v in h))
            ints=[int(v*lcm) for v in h]
            assert all(sum(int(g)*v for g,v in zip(col,ints))==0 for col in G[sel].T)
            return False,dict(types="dual",degree=degree,rows=sel.tolist(),weights=ints)
    return None


class CifarResNet:
    """Inference directly from the published option-A CIFAR ResNet parameters."""
    def __init__(self, path, count, dtype=torch.float64):
        checkpoint=torch.load(path,map_location="cpu",weights_only=True)
        self.par={k.removeprefix("module."):v.to(dtype=dtype) for k,v in checkpoint["state_dict"].items()}
        self.count=count
        self.mean=torch.tensor([.485,.456,.406],dtype=dtype).view(1,3,1,1)
        self.std=torch.tensor([.229,.224,.225],dtype=dtype).view(1,3,1,1)

    def conv(self,x,name,stride=1):
        return F.conv2d(x,self.par[name+".weight"],stride=stride,padding=1)

    def bn(self,x,name):
        return F.batch_norm(x,self.par[name+".running_mean"],self.par[name+".running_var"],
                            self.par[name+".weight"],self.par[name+".bias"],training=False,eps=1e-5)

    @torch.inference_mode()
    def __call__(self,imgs):
        x=torch.from_numpy(np.ascontiguousarray(imgs)).permute(0,3,1,2).to(dtype=self.mean.dtype)/255
        x=(x-self.mean)/self.std
        x=self.bn(self.conv(x,"conv1"),"bn1").relu()
        for layer in (1,2,3):
            for block in range(self.count):
                p=f"layer{layer}.{block}."
                stride=2 if layer>1 and block==0 else 1
                y=self.bn(self.conv(x,p+"conv1",stride),p+"bn1").relu()
                y=self.bn(self.conv(y,p+"conv2"),p+"bn2")
                if stride==2:
                    side=y.shape[1]//4
                    x=F.pad(x[:,:,::2,::2],(0,0,0,0,side,side))
                x=(x+y).relu()
        pooled=F.avg_pool2d(x,x.shape[-1]).flatten(1)
        return F.linear(pooled,self.par["linear.weight"],self.par["linear.bias"]).numpy()


def orbit(base,dirs):
    raw=base.astype(np.int16)[None]+(T.astype(np.int16) @ dirs.reshape(4,-1)).reshape(36,*base.shape)
    assert raw.min()>=0 and raw.max()<=255
    return raw.astype(np.uint8)


def archived_pixels(package):
    orig,a,b=package
    sites=np.argwhere(np.any(a!=b,axis=2))
    assert len(sites)==4
    r,c=sites.T
    rgb=a[r,c].astype(int)
    assert not np.any(rgb.sum(0)%4)
    mean=rgb.sum(0)//4
    gap=max(rgb-mean,key=lambda x:int(x@x))
    assert not np.any(gap%5)
    d=gap//5
    base=a.copy()
    base[r,c]=mean
    dirs=np.zeros((4,*a.shape),np.int16)
    for i,(r,c) in enumerate(sites):
        dirs[i,r,c]=d
    images=orbit(base,dirs)
    assert any(np.array_equal(a,z) for z in images[:NA]) and any(np.array_equal(b,z) for z in images[NA:])
    return orig,images


def contrast_dirs(img):
    x=img.astype(np.int32)
    pad=np.pad(x,((2,2),(2,2),(0,0)),mode="reflect")
    blur=sum(pad[i:i+32,j:j+32] for i,j in itertools.product(range(5),repeat=2))
    residual=np.rint((25*x-blur)/125).astype(np.int32)
    cap=np.minimum(x,255-x)//5
    direction=np.clip(residual,-cap,cap)
    for step in range(16,0,-1):
        cut=(np.sign(direction)*(abs(direction)*step//16)).astype(np.int16)
        dirs=np.zeros((4,*img.shape),np.int16)
        for i,(r,c) in enumerate(itertools.product((0,16),repeat=2)):
            dirs[i,r:r+16,c:c+16]=cut[r:r+16,c:c+16]
        energies=np.sum(dirs.astype(np.int64)**2,axis=(1,2,3))
        if np.any(energies==0):
            return None
        if int(((T*T) @ energies).max())*1000 <= img.size*255**2:
            return dirs
    return None


def contrast_pixels(img):
    dirs=contrast_dirs(img)
    return None if dirs is None else orbit(img,dirs)


def read_csv(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def official_test(root):
    data=(root/"test_batch").read_bytes()
    if hashlib.md5(data).hexdigest()!="40351d587109b95175f43aff81a1287e":
        raise ValueError("official torchvision test-batch digest differs")
    parsed=pickle.loads(data,encoding="bytes")
    return parsed[b"data"].reshape(-1,3,32,32).transpose(0,2,3,1),np.array(parsed[b"labels"])


def get_families(kind,s4,inputs):
    nat=s4/"results/native"
    if kind=="fresh":
        x,y=official_test(inputs)
        with np.load(nat/"native_test.npz") as f:
            assert np.array_equal(y,f["label"])
        excluded={int(row["source"]) for name in ("native","sliding")
                  for row in read_csv(nat/(name+"_cohorts.csv"))}
        selected=[]
        for c in range(10):
            ids=set(map(int,np.flatnonzero(y==c)))-excluded
            selected.extend(sorted(ids,key=lambda i:hashlib.sha256(f"JWS-degree6-{i}".encode()).digest())[:40])
        assert len(set(selected))==400 and not (set(selected)&excluded)
        for i in sorted(selected):
            yield i,int(y[i]),x[i],contrast_pixels(x[i]),None
        return
    with np.load(nat/"native_test.npz") as f:
        labels=f["label"]
    if kind=="selected":
        rows=[r for r in read_csv(nat/"sliding_selected.csv") if r["cohort"]=="blind" and r["head"]=="affine"]
        assets="sliding_witness_pixels.npz"
        def pack_key(r):
            return "affine_"+r["source"]
    else:
        rows=read_csv(nat/"sliding_blind_controls.csv")
        assets="sliding_blind_control_pixels.npz"
        def pack_key(r):
            return r["source"]
    with np.load(nat/assets) as f:
        for r in rows:
            i=int(r["source"])
            orig,ims=archived_pixels(f[pack_key(r)])
            yield i,int(labels[i]),orig,ims,r


class PaperHead:
    def __init__(self,s4,key):
        sys.path.insert(0,str(s4/"source"))
        import sliding
        import native_model as nm
        self.sliding=sliding
        self.nm=nm
        folder=s4/"results/native"
        self.pre=nm.load(folder/(key+"_preprocess.npz"))
        self.model=nm.load(folder/(key+"_affine_fourth.npz"))

    def __call__(self,img):
        features=self.sliding.descriptor(img,self.pre["W"])
        xx=self.nm.input_int(features,self.pre)
        return self.nm.scores(xx,self.model)/float(2**30)


def analyse(logit,truth):
    cert=[]
    base,rows=logit[0],logit[1:]
    values=np.sort(rows,axis=1)
    if np.min(values[:,-1]-values[:,-2])<=0:
        raise ValueError("non-strict winner")
    win=rows.argmax(1)
    observed=np.unique(win)
    uniform=len(set(win[:NA]))==len(set(win[NA:]))==1 and win[0]!=win[NA]
    if len(observed)==1:
        status="constant"
    elif uniform:
        status="exactly_four"
        # 2 sum_A(phi) = sum_B(phi); the quartic separator has positive slack for both groups.
        assert np.all(BAL @ basis(3)[0]==0) and np.all((PP-962)*BAL>0)
        cert.append(dict(types="uniform",wa=int(win[0]),wb=int(win[NA])))
    else:
        feasible,witness=strict_degree_test(win,3)
        cert.append(witness)
        if feasible:
            status="cubic_fits"
        else:
            higher,other=strict_degree_test(win,4)
            cert.append(other)
            status="exactly_four" if higher else "above_four"
    other=max((j for j in range(len(base)) if j!=truth),key=lambda j:float(base[j]))
    margin=rows[:,truth]-rows[:,other]
    contrast=float(BAL @ margin/24)
    return dict(status=status,n_labels=len(observed),true_wins=int((win==truth).sum()),
                base_correct=int(base.argmax()==truth),uniform=int(uniform),
                min_topgap=float(np.min(values[:,-1]-values[:,-2])),contrast=contrast,
                any_source_error_flip=int(truth in observed and len(observed)>1),
                spread=float(np.ptp(margin)),wa=int(win[0]),wb=int(win[NA])),cert


def main(args):
    s4=args.s4.resolve()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(args.threads)
    basis(3)
    if args.model in ("net20","net56"):
        size=int(args.model[3:])
        h=CifarResNet(args.inputs/f"resnet{size}.th",(size-2)//6)
    else:
        h=PaperHead(s4,"sliding" if args.model=="paper" else "fixed")
    outputs,proof,raw={}, {}, {}
    for i,y,x,im,meta in get_families(args.panel,s4,args.inputs):
        if im is None:
            outputs[i]={"status":"ineligible","truth":y}
            continue
        logits=h(np.concatenate((x[None],im)))
        res,certificate=analyse(logits,y)
        res["truth"]=y
        res["min_psnr"]=10*math.log10(255**2/np.max(np.mean((x.astype(float)[None]-im)**2,axis=(1,2,3))))
        if args.panel=="selected":
            res["paper_previously_robust"]=int(meta["robust"])
            if args.model=="paper":
                assert res["uniform"] and (res["wa"],res["wb"])==(int(meta["winner_a"]),int(meta["winner_b"]))
        if args.panel!="fresh" and args.model in ("paper","haar"):
            assert np.all(logits[1:1+NA]==logits[[1]]) and np.all(logits[1+NA:]==logits[[1+NA]])
        outputs[i]=res
        if certificate:
            proof[i]=certificate
        raw[str(i)]=logits
        if len(outputs)%100==0:
            print(args.panel,args.model,len(outputs),flush=True)
    prefix=args.panel+"_"+args.model
    keys=list(dict.fromkeys(k for row in outputs.values() for k in row))
    with (args.out/(prefix+".csv")).open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["source",*keys],lineterminator="\n")
        writer.writeheader()
        writer.writerows({"source":i,**row} for i,row in outputs.items())
    (args.out/(prefix+"_witness.json")).write_text(json.dumps(proof),encoding="utf-8")
    np.savez_compressed(args.out/(prefix+"_scores.npz"),**raw)
    counts={v:sum(r["status"]==v for r in outputs.values()) for v in {r["status"] for r in outputs.values()}}
    print(prefix,len(outputs),counts,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s4",type=Path)
    parser.add_argument("inputs",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("panel",choices=["controls","selected","fresh"])
    parser.add_argument("model",choices=["paper","haar","net20","net56"])
    parser.add_argument("--threads",type=int,default=3)
    main(parser.parse_args())
