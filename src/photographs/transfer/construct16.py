"""Model-specific KTH sample-c construction on an integer RGB grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import hashlib
import multiprocessing
import os

import numpy as np
import pandas as pd
from PIL import Image

from transfer import AMPLITUDES, METHODS, OFFSETS, TARGETS, configure, features, make_gallery


def render16(path, a, b, t):
    rad = np.clip((1-t)*path.radiance(a)+t*path.radiance(b),0,1)
    srgb = np.where(rad<=.0031308,12.92*rad,1.055*rad**(1/2.4)-.055)
    resized = np.stack([np.asarray(Image.fromarray(srgb[:,:,ch].astype(np.float32))
                                   .resize((224,224),Image.Resampling.BICUBIC)) for ch in range(3)],axis=2)
    return np.rint(np.clip(resized.astype(float),0,1)*65535).astype(np.uint16)


def setup(root, inputs, out):
    global EVIDENCE, INPUTS, OUTPUT, CL, SCORE
    EVIDENCE=configure(root)
    INPUTS=Path(inputs)
    OUTPUT=Path(out)
    CL,SCORE=make_gallery(EVIDENCE,"KTH")


def get_source(spec, scale, code, manifest):
    name=f"{spec}__{scale}_{code}.png"
    path=INPUTS/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest.loc[(spec,scale,code),"sha256"]
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def choose_path(spec,group,scale,pose):
    from kth import Blend
    indices=sorted(combinations(group.keys(),2),key=lambda p:
        hashlib.sha256(f"{spec}|{scale}|{pose}|{p[0]}|{p[1]}".encode()).digest())
    # Endpoints are reused for all equal-grid pairs in the same resize mode.
    labels={}
    for left,right in indices:
        path=Blend({left:group[left],right:group[right]})
        unequal=group[left].shape[:2]!=group[right].shape[:2]
        winners=[]
        for code,t in ((left,0.),(right,1.)):
            if (code,unequal) not in labels:
                labels[code,unequal]=SCORE.winner(features(CL.run(render16(path,left,right,t))))
            winners.append(labels[code,unequal])
        if winners[0]!=winners[1]:
            return path,left,right,winners[0],winners[1]
    return None


def recorded(spec,folder):
    from kth import SCALES,POSES,resize
    manifest=pd.read_csv(EVIDENCE/"external/results/sources.csv").set_index(["specimen","scale","idx"])
    records,pairs=[],[]
    selected=None
    for scale in SCALES:
        for pose,codes in enumerate(POSES):
            group={code:get_source(spec,scale,code,manifest) for code in codes}
            frames={k:CL.run(resize(im)) for k,im in group.items()}
            for code,fr in frames.items():
                label=SCORE.labels[SCORE.winner(features(fr))]
                records.append(dict(specimen=spec,scale=scale,pose=pose,light=code,winner=label,correct=int(label==spec)))
            for a,b in combinations(codes,2):
                ha,hb=[np.asarray(frames[k].h,dtype=float) for k in (a,b)]
                pairs.append(dict(specimen=spec,scale=scale,pose=pose,a=a,b=b,dh=np.max(np.abs(ha-hb))))
            if selected is None:
                choice=choose_path(spec,group,scale,pose)
                if choice:
                    selected=scale,pose,*choice
    pd.DataFrame(records).to_csv(folder/"recorded.csv",index=False)
    pd.DataFrame(pairs).to_csv(folder/"light_pairs.csv",index=False)
    assert len(records)==36 and len(pairs)==54
    return selected


def limit_mix(path,a,b,left_class):
    lo,hi=0.,1.
    for _ in range(20):
        t=(lo+hi)/2
        w=SCORE.winner(features(CL.run(render16(path,a,b,t))))
        if w==left_class:
            lo=t
        else:
            hi=t
    return (lo+hi)/2


def save_png(folder,stem,arrays):
    import cv2
    for side,im in zip("ab",arrays):
        bgr=cv2.cvtColor(im,cv2.COLOR_RGB2BGR)
        dest=folder/(stem+"_"+side+".png")
        assert im.dtype==np.uint16 and cv2.imwrite(str(dest),bgr)
        decoded=cv2.cvtColor(cv2.imread(str(dest),cv2.IMREAD_UNCHANGED),cv2.COLOR_BGR2RGB)
        assert np.array_equal(im,decoded) and decoded.dtype==np.uint16


def search(spec,folder,choice):
    from chroma import Tangents,images,raw_direction,covariance_direction
    scale,pose,path,a,b,left_w,right_w=choice
    t0=limit_mix(path,a,b,left_w)
    ts=list(dict.fromkeys(float(np.clip(t0+off,0,1)) for off in OFFSETS))
    bases=[render16(path,a,b,t) for t in ts]
    tangents=Tangents(bases[0],CL)
    rows,blocks,availability=[],[],[]
    best={}
    directions={"gradient":raw_direction,"covariance":covariance_direction}
    for k in TARGETS:
        full=tangents.direction(k)
        for method in METHODS:
            d=full if method=="projected" else directions[method](tangents,k)
            available=full is not None and d is not None and np.linalg.norm(d)>0
            availability.append(dict(specimen=spec,target=k,method=method,available=int(available),centres=len(ts)))
            if not available:
                continue
            if method!="projected":
                d=d*(np.linalg.norm(full)/np.linalg.norm(d))
            for amp in AMPLITUDES:
                for t,base in zip(ts,bases):
                    pair=images(base,d,amp)
                    fa,fb=[CL.run(im) for im in pair]
                    result=SCORE.check(fa,fb,k)
                    correct=spec in (result["winner_a"],result["winner_b"])
                    row=dict(trial=len(rows),specimen=spec,method=method,target=k,amplitude=amp,t=t,
                             true_on_one_side=int(correct),**result)
                    rows.append(row)
                    blocks.append((features(fa),features(fb),fa.h.astype(float),fb.h.astype(float)))
                    if result["certified"]:
                        for key in ([method,method+"_correct"] if correct else [method]):
                            if key not in best or row["ball_margin"]>best[key][0]["ball_margin"]:
                                best[key]=(row,pair)
    pd.DataFrame(availability).to_csv(folder/"directions.csv",index=False)
    if blocks:
        arrays={key:np.stack(v) for key,v in zip(("xa","xb","ha","hb"),zip(*blocks))}
        np.savez_compressed(folder/"features.npz",**arrays)
    if rows:
        pd.DataFrame(rows).to_csv(folder/"candidates.csv",index=False)
    for key,(row,pair) in best.items():
        save_png(folder,key,pair)
        pd.DataFrame([row]).to_csv(folder/(key+"_selected.csv"),index=False)
    return dict(scale=scale,pose=pose,light_a=a,light_b=b,t0=t0,left_label=SCORE.labels[left_w],
                right_label=SCORE.labels[right_w],centres=len(ts),candidate_count=len(rows),
                certified_methods=",".join(m for m in METHODS if m in best))


def process(spec):
    folder=OUTPUT/"specimens"/spec
    folder.mkdir(exist_ok=True,parents=True)
    choice=recorded(spec,folder)
    details={} if choice is None else search(spec,folder,choice)
    pd.DataFrame([dict(specimen=spec,path_found=int(choice is not None),**details)]).to_csv(folder/"path.csv",index=False)
    print(spec,details.get("candidate_count",0),details.get("certified_methods",""),flush=True)
    return spec


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",required=True,type=Path)
    parser.add_argument("--kth-inputs",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    source=pd.read_csv(args.evidence/"external/results/sources.csv")
    cases=sorted(set(source.loc[source["sample"]=="sample_c","specimen"]))
    assert len(cases)==11
    # Each worker has single-thread math and receives the same frozen inputs.
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn"),
                             initializer=setup,initargs=(args.evidence.resolve(),args.kth_inputs.resolve(),args.out.resolve())) as pool:
        completed=list(pool.map(process,cases))
    assert completed==cases


if __name__=="__main__":
    main()
