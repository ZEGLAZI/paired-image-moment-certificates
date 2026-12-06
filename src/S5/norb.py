"""Exhaustive paired affine explanations across six lighting conditions, with camera lock."""
import argparse
import csv
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

D = 16384
C = 65536
DEN = D * C * 1000
MIN = DEN // 10**8 + 1
SETS = [s for k in (1, 2, 3) for s in itertools.combinations(range(8), k)]
SIZE = np.array(list(map(len, SETS)))
MASK = np.array([[i in s for i in range(8)] for s in SETS], dtype=np.int64)
DISC = (0, 8, 16, 24, 32)
HOLD = (4, 12, 20, 28)


def load(p):
    with np.load(p) as data:
        return {k: data[k] for k in data.files}


def evaluate(root, model, family, cam):
    par = load(root / "models" / (model + ".npz"))
    assert not par["q"].size
    data = load(root / "models" / f"{model}_c{cam}.npz")
    n = data["n"].astype(np.int64)
    weights, bias = par["l"].astype(np.int64), par["b"].astype(np.int64)
    raw = n @ weights.T + bias * D
    assert np.array_equal(raw * D, data["scores"])
    # Bound every accumulator used below, including intermediate sums over all eight coordinates.
    h, g = int(abs(n).max()), 2*int(abs(weights).max())
    assert 4000*h*g*n.shape[1] + 4000*int(abs(bias).max())*D + 2*D*g*n.shape[1] < 2**63
    coordinates = np.arange(n.shape[1]-8, n.shape[1]) if family == "fourth" else np.arange(8)
    groups = {}
    for i, (truth, meta) in enumerate(zip(data["label"], data["info"])):
        key = (int(truth), *map(int, meta[:3]))
        groups.setdefault(key, {})[int(meta[3])] = i
    assert len(groups) == 25*45 and all(len(gp)==6 for gp in groups.values())
    pairs = {}
    for key, group in sorted(groups.items()):
        ids = [group[i] for i in range(6)]
        scores, feat = raw[ids], n[ids]
        wins = scores.argmax(axis=1)
        if key[0] not in wins or len(set(wins)) == 1:
            continue
        if (np.sort(scores,axis=1)[:,-1] == np.sort(scores,axis=1)[:,-2]).any():
            raise RuntimeError("an observed tie needs separate treatment")
        six, at = {}, {}
        for b,w in enumerate(wins):
            js = np.flatnonzero(np.arange(len(weights)) != w)
            gap = weights[w] - weights[js]
            wg = gap[:,coordinates]
            donor = (scores[:,[w]] - scores[:,js])*1000
            delta = (feat[b,coordinates]-feat[:,coordinates])[:,None,:] * wg * 1000
            insert = delta + D*abs(wg)
            all_lower = donor[:,:,None] - D*abs(gap).sum(1)[None,:,None] + insert @ MASK.T
            six[b] = all_lower.min((0,1))
            at[b] = (donor[:,:,None] + delta @ MASK.T).min(axis=1)
        for a,b in itertools.combinations(range(6),2):
            if wins[a]==wins[b] or key[0] not in (wins[a],wins[b]):
                continue
            both = np.minimum(six[a],six[b])
            swap = np.minimum(at[a][b],at[b][a])
            pairs[key+(a,b)] = (int(wins[a]),int(wins[b]),both,swap)
    return pairs


def summarise(pairs):
    out = {}
    for k in (1,2,3):
        hits = [key for key,(_,_,v,_) in pairs.items() if np.any(v[SIZE<=k]>=MIN)]
        out[k] = {"pairs":len(hits), "objects":len({key[:2] for key in hits})}
    return out


def nominate(left, right, cap, strategy):
    choices = {}
    for key,(a,b,valid,swap) in left.items():
        if key[3] not in DISC:
            continue
        candidates = valid if strategy=="six" else swap
        indices = np.flatnonzero((SIZE<=cap) & (candidates>=MIN))
        if not len(indices):
            continue
        idx = min(map(int,indices),key=lambda j:(SIZE[j],-int(candidates[j]),SETS[j]))
        order = (int(SIZE[idx]),-int(candidates[idx]),key[2:],SETS[idx])
        obj=key[:2]
        if obj not in choices or order < choices[obj][0]:
            choices[obj]=(order,key,idx,a,b)
    rows=[]
    for obj,(_,key,i,win_a,win_b) in sorted(choices.items()):
        nearest=min(HOLD,key=lambda x:(min(abs(x-key[3]),36-abs(x-key[3])),x))
        row=dict(category=obj[0],instance=obj[1],elevation=key[2],azimuth=key[3],a=key[4],b=key[5],
                 wa=win_a,wb=win_b,subset=",".join(map(str,SETS[i])),size=len(SETS[i]),
                 left_six_num=int(left[key][2][i]),left_swap_num=int(left[key][3][i]))
        for view,az in (("same",key[3]),("held",nearest)):
            other=right.get(key[:3]+(az,)+key[4:])
            aligned=bool(other is not None and other[:2]==(win_a,win_b))
            row[view+"_opportunity"]=int(aligned)
            row[view+"_cert"]=int(aligned and other[2][i]>=MIN)
            row[view+"_num"]=int(other[2][i]) if aligned else ""
        rows.append(row)
    return rows


def main(root,out):
    out.mkdir(exist_ok=True,parents=True)
    overview,records=[],[]
    for model,family in (("affine_fourth","fourth"),("full_affine_fourth","fourth"),("affine_fourth","PC")):
        left,right=(evaluate(root,model,family,c) for c in (0,1))
        totals=[summarise(p) for p in (left,right)]
        if family=="fourth":
            expected=(2,7) if model=="affine_fourth" else (0,0)
            assert tuple(s[1]["pairs"] for s in totals)==expected
        for cap in (1,2,3):
            for strategy in ("six","swap"):
                base=dict(model=model,family=family,cap=cap,selection=strategy)
                nom=nominate(left,right,cap,strategy)
                records.extend([{**base,**r} for r in nom])
                fields=("same_opportunity","same_cert","held_opportunity","held_cert")
                overview.append({**base,"eligible_left":len(left),"eligible_right":len(right),
                                 "left_pairs":totals[0][cap]["pairs"],"right_pairs":totals[1][cap]["pairs"],
                                 "left_objects":totals[0][cap]["objects"],"right_objects":totals[1][cap]["objects"],
                                 "nominated":len(nom),**{x:sum(r[x] for r in nom) for x in fields}})
    for name,rows in (("norb",overview),("norb_nominations",records)):
        with (out / (name+".csv")).open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps([r for r in overview if r["cap"]==2],indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s4_results",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    main(args.s4_results,args.out)
