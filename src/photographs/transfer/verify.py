"""Recompute every stored candidate decision by exact integer comparisons; replay each retained PNG."""
import argparse
from hashlib import sha256
from pathlib import Path
import math
import itertools
from collections import Counter

import numpy as np
import pandas as pd

from transfer import configure, features, make_gallery, METHODS, TARGETS, AMPLITUDES


def integer_grid(*arrays):
    # Every finite binary64 value is an exact dyadic. This common scale leaves at
    # least all 53 mantissa bits of the smallest non-zero entry as integer bits.
    smallest=0
    for a in arrays:
        nz=np.asarray(a)[np.asarray(a)!=0]
        if len(nz):
            smallest=min(smallest,int(np.frexp(np.abs(nz))[1].min()))
    power=53-smallest
    if power>900:
        raise ArithmeticError("Unexpected subnormal inputs to the texture descriptor.")
    conv=np.frompyfunc(int,1,1)
    out=[conv(np.ldexp(a,power)) for a in arrays]
    return (1<<power),out


def exact_rows(prototypes,labels,arrays,targets):
    xa,xb,ha,hb=(arrays[k] for k in ("xa","xb","ha","hb"))
    d,(p,aa,bb)=integer_grid(prototypes,xa,xb)
    hd,(h0,h1)=integer_grid(ha,hb)
    hpass=np.abs(h0-h1).max(axis=1)*50000<=hd
    dd=d*d
    norms=(p*p).sum(axis=1)
    p_t=p.T.copy()
    # Full multivariate nearest-prototype decisions use dot products for speed.
    sa=2*(aa@p_t)-norms
    sb=2*(bb@p_t)-norms
    rank_a=sa.argmax(axis=1)
    rank_b=sb.argmax(axis=1)
    steps=aa-bb
    coords=63+targets
    idx=np.arange(len(targets))
    dz=steps[idx,coords]
    xpass=((steps*steps).sum(axis=1)-dz*dz)*250000<=dd
    common=hpass&xpass
    switches=rank_a!=rank_b
    out=[]
    for n in range(len(aa)):
        passed=bool(common[n] and switches[n] and dz[n]!=0)
        if passed:
            k=coords[n]
            midpoint=aa[n]+bb[n]
            for w,x,scores in ((rank_a[n],aa[n],sa[n]),(rank_b[n],bb[n],sb[n])):
                c2=midpoint.copy()
                c2[k]=2*x[k]
                cm=p@c2-norms
                diff=p-p[w]
                np2=(diff*diff).sum(axis=1)-diff[:,k]*diff[:,k]
                for j in range(len(p)):
                    if j==w:
                        continue
                    actual=scores[w]-scores[j]
                    margin=cm[w]-cm[j]
                    excess=margin*100000000-dd
                    # Positive margin exceeding the 1e-8 guard and the exact
                    # support-function loss 2 * 1e-3 * ||p_w-p_j|| off target.
                    if (actual*100000000<=dd or excess<=0 or
                        excess*excess<=(200000*d)**2*np2[j]):
                        passed=False
                        break
                if not passed:
                    break
        out.append((labels[rank_a[n]],labels[rank_b[n]],int(common[n]),int(passed)))
    return out


def pvalue(a,b):
    if not a+b:
        return 1.
    return sum(math.comb(a+b,i) for i in range(a,a+b+1))/(2**(a+b))


def run(root, result, inputs=None):
    if inputs:
        from kth import CKEYS, SCALES, POSES
    import cv2
    cl,model=make_gallery(root,"KTH")
    with np.load(result/"KTH_model.npz") as m:
        assert np.array_equal(m["prototypes"],model.p) and np.array_equal(m["labels"],model.labels)
    if inputs:
        from kth import resize
        from PIL import Image
        source=pd.read_csv(root/"external/results/sources.csv")
        cohort=source[(source["sample"]=="sample_c")&(source.scale.isin(SCALES))]
        refs=source[(source.scale==6)&(source.idx==1)]
        assert len(set(cohort.sha256))==396 and len(refs)==44 and not (set(cohort.sha256)&set(refs.sha256))
        # Compare nearest-reference predictions obtained by decoding the enrolment images.
        reference_peak=0.
        for i,name in enumerate(model.labels):
            path=inputs/(name+"__6_1.png")
            assert sha256(path.read_bytes()).hexdigest()==refs.set_index("specimen").loc[name,"sha256"]
            with Image.open(path) as im:
                x=features(cl.run(resize(np.array(im.convert("RGB")))))
            reference_peak=max(reference_peak,float(np.max(np.abs(x-model.p[i]))))
            assert model.winner(x)==i
        print("Maximum re-extracted reference coordinate difference:",reference_peak)
    panel=[]; decisions=[]; records=[]; pairs=[]; paths=[]; n_renders=0
    for folder in sorted((result/"specimens").iterdir()):
        spec=folder.name
        path=pd.read_csv(folder/"path.csv")
        paths.append(path)
        records.append(pd.read_csv(folder/"recorded.csv"))
        pairs.append(pd.read_csv(folder/"light_pairs.csv"))
        for method in METHODS:
            panel.append(dict(specimen=spec,method=method,candidates=0,any_switch=0,
                              any_common_switch=0,certified=0,correct_certificate=0))
        if not int(path.iloc[0].path_found):
            continue
        rows=pd.read_csv(folder/"candidates.csv",float_precision="round_trip")
        directions=pd.read_csv(folder/"directions.csv")
        assert len(directions)==len(METHODS)*len(TARGETS)
        expected=(directions.available*directions.centres).sum()*len(AMPLITUDES)
        assert len(rows)==expected and np.array_equal(rows.trial,np.arange(len(rows)))
        with np.load(folder/"features.npz") as nums:
            exact=exact_rows(model.p,model.labels,nums,rows.target.to_numpy())
            assert set(rows.specimen)=={spec}
            recorded=rows[["winner_a","winner_b","common","certified"]].itertuples(index=False,name=None)
            for i,(real,claimed) in enumerate(zip(exact,recorded,strict=True)):
                assert tuple(real)==tuple(claimed),(spec,i,real,claimed)
            for meta in sorted(folder.glob("*_selected.csv")):
                stem=meta.name.removesuffix("_selected.csv");selected=pd.read_csv(meta).iloc[0]
                idx=int(selected.trial)
                assert rows.iloc[idx].certified==1
                for side in "ab":
                    img=cv2.imread(str(folder/(stem+"_"+side+".png")),cv2.IMREAD_UNCHANGED)
                    assert img.dtype==np.uint16
                    fr=cl.run(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
                    assert np.array_equal(features(fr),nums["x"+side][idx])
                    assert np.array_equal(fr.h,nums["h"+side][idx])
                n_renders+=1
        for line in panel[-3:]:
            g=rows[rows.method==line["method"]]
            pos=g[g.certified==1]
            truth=(g.winner_a==spec)|(g.winner_b==spec)
            assert np.array_equal(truth.astype(int),g.true_on_one_side)
            line.update(candidates=len(g),any_switch=int(g.switch.any()),
                        any_common_switch=int((g.switch*g.common).any()),
                        certified=int(bool(len(pos))),correct_certificate=int((truth & (g.certified==1)).any()))
        decisions.append(rows)
    per=pd.DataFrame(panel); assert len(per)==33
    ps=pd.concat(paths,ignore_index=True); r=pd.concat(records,ignore_index=True); o=pd.concat(pairs,ignore_index=True)
    assert len(ps)==11 and len(r)==396 and len(o)==594
    total=per.groupby("method")[["candidates","any_switch","any_common_switch","certified","correct_certificate"]].sum()
    assert len(r[["specimen","scale","pose","light"]].drop_duplicates())==396
    out=result/"summary";out.mkdir(exist_ok=True)
    per.to_csv(out/"by_specimen.csv",index=False);total.to_csv(out/"by_method.csv")
    ps.to_csv(out/"paths.csv",index=False);r.to_csv(out/"recorded.csv",index=False)
    o.to_csv(out/"lighting_pairs.csv",index=False)
    participants=per.pivot(index="specimen",columns="method",values="certified")
    paired=[]
    for ctrl in ("gradient","covariance"):
        wins=int(((participants.projected==1)&(participants[ctrl]==0)).sum())
        losses=int(((participants.projected==0)&(participants[ctrl]==1)).sum())
        paired.append(dict(control=ctrl,full_only=wins,control_only=losses,
                           raw_one_sided_p=pvalue(wins,losses)))
    paired.sort(key=lambda t:t["raw_one_sided_p"])
    prev=0
    for i,c in enumerate(paired):
        prev=max(prev,min(1,(2-i)*c["raw_one_sided_p"]))
        c["holm_p"]=prev
    pd.DataFrame(paired).to_csv(out/"paired.csv",index=False)
    if decisions:
        dd=pd.concat(decisions)
        diag=dd.assign(hpass=dd.dh<=2e-5,xpass=dd.dx<=.002,uniform=dd.ball_margin>1e-8)
        cols=["switch","common","hpass","xpass","uniform","certified"]
        diag.groupby(["specimen","method"])[cols].sum().to_csv(out/"diagnostics.csv")
    print(total.to_string())
    print("Physical photos correct",int(r.correct.sum()),"/",len(r),"; eligible lighting paths",int(ps.path_found.sum()),"/",len(ps))
    print("Original light pairs passing h",int((o.dh<=2e-5).sum()),"/",len(o),"; minimum",o.dh.min())
    print(pd.DataFrame(paired).to_string(index=False))
    print("All",int(total.candidates.sum()),"candidate outcomes were verified by exact integer arithmetic.",
          n_renders,"selected PNG pairs, including correct-side examples, decoded and matched.")
    print("Per-specimen positives:",list(participants.index[participants.projected==1]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--kth-inputs",type=Path)
    args=p.parse_args()
    run(configure(args.evidence),args.out,args.kth_inputs)
