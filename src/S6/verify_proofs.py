"""Verify a compressed cubic exclusion using only its queried winners. NumPy suffices
for the algebraic check. Turn on --run-models to query both precisions from native RGB.
"""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def check_algebra(proof):
    controls = np.array(proof["controls"],dtype=np.int64)
    winners = np.array(proof["winners"],dtype=int)
    assert len(controls)==len(winners)==len(set(map(tuple,controls)))
    assert 0<len(controls)<=proof["full_grid"] and controls.shape[1]==4
    monomials=[v for k in range(4) for v in itertools.combinations_with_replacement(range(4),k)]
    raw=np.column_stack([controls[:,v].prod(axis=1) for v in monomials]).astype(object)
    balance=np.zeros((10,35),dtype=object)
    used=set()
    for k,rival,weight in proof["comparisons"]:
        assert 0<=k<len(controls) and 0<=rival<10 and 0<=winners[k]<10 and winners[k]!=rival
        assert type(weight) is int and weight>0
        assert (k,rival) not in used
        used.add((k,rival))
        balance[winners[k]] += raw[k]*weight
        balance[rival] -= raw[k]*weight
    assert len({k for k,_ in used})==len(winners)
    assert np.all(balance==0)


def check_images(proofs,s5,inputs,model_dir,threads):
    sys.path.insert(0,str(s5.resolve()))
    import torch
    from audit_model import CifarNet,model_file
    from orbits import CifarResNet, contrast_dirs, official_test
    torch.set_num_threads(threads)
    x=official_test(inputs)[0]
    external=np.load(inputs/"cifar10.1_v6_data.npy")
    models={}
    report=[]
    for proof in proofs:
        name=proof["model"]
        if name not in models:
            if name=="cifarnet":
                path=model_file(model_dir)
                models[name]=[CifarNet(path,d).scores for d in (torch.float32,torch.float64)]
            else:
                size={"net20":20,"net56":56}[name]
                models[name]=[CifarResNet(inputs/f"resnet{size}.th",(size-2)//6,d)
                              for d in (torch.float32,torch.float64)]
        image=(external if proof["panel"]=="external" else x)[proof["source"]]
        assert hashlib.sha256(image.tobytes()).hexdigest()==proof["source_sha256"]
        dirs=contrast_dirs(image)
        t=np.array(proof["controls"],dtype=np.int16)
        data=image.astype(np.int16)[None]+(t @ dirs.reshape(4,-1)).reshape(-1,*image.shape)
        assert data.min()>=0 and data.max()<=255
        energy=((data.astype(np.int64)-image[None].astype(np.int64))**2).sum(axis=(1,2,3))
        assert np.all(energy*1000 <= image.size*255**2)
        margins=[]
        for model in models[name]:
            logits=model(data.astype(np.uint8))
            assert np.array_equal(logits.argmax(1),proof["winners"])
            gap=np.diff(np.sort(logits)[:,-2:],axis=1).min()
            assert gap>0
            margins.append(float(gap))
        report.append(dict(model=name,panel=proof["panel"],source=proof["source"],support=len(t),
                           full_grid=proof["full_grid"],min_gap_fp32=margins[0],min_gap_fp64=margins[1]))
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("proofs",type=Path)
    cli.add_argument("--run-models",action="store_true")
    for n in ("s5","inputs","model-dir","report"): cli.add_argument("--"+n,type=Path)
    cli.add_argument("--threads",type=int,default=3)
    a=cli.parse_args()
    proofs=json.loads(a.proofs.read_text())
    assert len({(p["panel"],p["model"],p["source"]) for p in proofs})==len(proofs)
    for p in proofs: check_algebra(p)
    print(len(proofs),"exclusions;",sum(len(p["controls"]) for p in proofs),"support variants of",
          sum(p["full_grid"] for p in proofs),"measured variants.",flush=True)
    if a.run_models:
        if None in (a.s5,a.inputs,a.model_dir): cli.error("--s5, --inputs and --model-dir are needed for inference")
        report=check_images(proofs,a.s5,a.inputs,a.model_dir,a.threads)
        if a.report: a.report.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print("All compact witnesses independently replayed in both precisions.",flush=True)
