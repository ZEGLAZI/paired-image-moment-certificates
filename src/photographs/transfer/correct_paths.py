"""Replicate single-feature RGB certificates on KTH samples a and b with a true-class endpoint."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import multiprocessing
import hashlib

import numpy as np
import pandas as pd

import construct16 as rgb
from transfer import features,TARGETS


def required_delta(p,q):
    d=p-q
    bounds=[]
    for k in TARGETS:
        idx=63+k
        den=abs(d[idx])
        bounds.append((1e-8+.002*np.linalg.norm(np.delete(d,idx)))/den if den else np.inf)
    return float(min(bounds)),TARGETS[int(np.argmin(bounds))]


def process(spec):
    import kth
    folder=rgb.OUTPUT/"correct_paths"/spec
    folder.mkdir(exist_ok=True,parents=True)
    manifest=pd.read_csv(rgb.EVIDENCE/"external/results/sources.csv").set_index(["specimen","scale","idx"])
    records,eligible=[],[]
    truth_idx=np.flatnonzero(rgb.SCORE.labels==spec).item()
    best_paths={}
    for sc in kth.SCALES:
        for pose,codes in enumerate(kth.POSES):
            images={k:rgb.get_source(spec,sc,k,manifest) for k in codes}
            endpoint={}
            for k,im in images.items():
                w=rgb.SCORE.winner(features(rgb.CL.run(kth.resize(im))))
                records.append(dict(specimen=spec,scale=sc,pose=pose,light=k,winner=rgb.SCORE.labels[w],correct=int(w==truth_idx)))
            def pairhash(pair):
                return hashlib.sha256(f"{spec}|{sc}|{pose}|{pair[0]}|{pair[1]}".encode()).digest()
            for a,b in sorted(combinations(images.keys(),2),key=pairhash):
                path=kth.Blend({a:images[a],b:images[b]})
                different_sizes=images[a].shape[:2]!=images[b].shape[:2]
                for code,t in ((a,0.),(b,1.)):
                    key=(code,different_sizes)
                    if key not in endpoint:
                        endpoint[key]=rgb.SCORE.winner(features(rgb.CL.run(rgb.render16(path,a,b,t))))
                wa,wb=endpoint[a,different_sizes],endpoint[b,different_sizes]
                if (wa==truth_idx)==(wb==truth_idx):
                    continue
                ca,cb,rival=(a,b,wb) if wa==truth_idx else (b,a,wa)
                requirement,target=required_delta(rgb.SCORE.p[truth_idx],rgb.SCORE.p[rival])
                idx=len(eligible)
                rec=dict(specimen=spec,eligible_id=idx,scale=sc,pose=pose,light_a=ca,light_b=cb,
                         endpoint_rival=rgb.SCORE.labels[rival],requirement=requirement,predicted_target=target)
                eligible.append(rec)
                item=(sc,pose,path,ca,cb,truth_idx,rival)
                if "first" not in best_paths:
                    best_paths["first"]=(idx,requirement,item)
                if "ranked" not in best_paths or requirement<best_paths["ranked"][1]:
                    best_paths["ranked"]=(idx,requirement,item)
    pd.DataFrame(records).to_csv(folder/"recorded.csv",index=False)
    pd.DataFrame(eligible,columns=("specimen","eligible_id","scale","pose","light_a","light_b",
                                  "endpoint_rival","requirement","predicted_target")).to_csv(folder/"eligible.csv",index=False)
    saved={};rows=[]
    for policy in ("first","ranked"):
        if not best_paths:
            rows.append(dict(specimen=spec,policy=policy,path_found=0,eligible_count=0))
            continue
        idx,required,choice=best_paths[policy]
        if idx not in saved:
            case=folder/f"path_{idx:03}"
            case.mkdir(exist_ok=True)
            saved[idx]=rgb.search(spec,case,choice)
        rows.append(dict(specimen=spec,policy=policy,path_found=1,eligible_count=len(eligible),
                         eligible_id=idx,requirement=required,**saved[idx]))
    pd.DataFrame(rows).to_csv(folder/"policies.csv",index=False)
    print(spec,len(eligible),[(r["policy"],r.get("eligible_id"),r.get("certified_methods")) for r in rows],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",required=True,type=Path)
    parser.add_argument("--kth-inputs",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    source=pd.read_csv(args.evidence/"external/results/sources.csv")
    cases=sorted(set(source.loc[source["sample"].isin(("sample_a","sample_b")),"specimen"]))
    assert len(cases)==22
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn"),
                             initializer=rgb.setup,initargs=(args.evidence.resolve(),args.kth_inputs.resolve(),args.out.resolve())) as pool:
        list(pool.map(process,cases))


if __name__=="__main__":
    main()
