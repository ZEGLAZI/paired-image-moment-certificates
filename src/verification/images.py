"""Read the retained RGB arrays and enclose Proposition 2 against every rival."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from balls import arb, matrix, col, vec, norm, dot, exact, require, floor64, ceil64, GUARD, EH, EX, evidence_root

ROOT = evidence_root()
os.environ['JWS_LUMI'] = str(ROOT / 'jws_lumi')
os.environ['JWS_ROOT'] = str(ROOT / 'jws_measure')
sys.path.insert(0, str(ROOT / 'external'))
from kth import gallery
from smooth import Smooth
from vision import Classifier
from native import FullScore
from replay import decode
import torch


from image_bounds import Frozen, model_arrays


def audit_pair(cl, model, arrays, k, case, native, native_exact, native_primary):
    a,b = [cl.run(x) for x in arrays]
    require(a.w != b.w and a.z[k] != b.z[k], case+" label or coordinate did not change")
    if native:
        require(np.array_equal(np.delete(a.z,k), np.delete(b.z,k)), case+" other grid codes differ")
    elif not (np.array_equal(arrays[0][:,:,0]+arrays[0][:,:,1], arrays[1][:,:,0]+arrays[1][:,:,1])
              and np.array_equal(arrays[0][:,:,2], arrays[1][:,:,2])):
        raise ArithmeticError(case+" channel invariance failed")
    ha,hb = vec(a.h),vec(b.h)
    difference_h = max(abs(x-y).upper() for x,y in zip(ha,hb))
    x0,x1 = [vec(np.r_[frame.f,frame.z]) for frame in (a,b)]
    target = len(a.f)+k
    difference_x = norm([x-y for i,(x,y) in enumerate(zip(x0,x1)) if i!=target])
    h = [(x+y)/2 for x,y in zip(ha,hb)]
    center = [(x+y)/2 for x,y in zip(x0,x1)]
    common = difference_h <= 2*EH and difference_x <= 2*EX
    exact_obs = (np.array_equal(a.h,b.h) and np.array_equal(a.f,b.f)
                 and np.array_equal(a.raw,b.raw))
    if native:
        require(exact_obs == native_exact, case+" exact native endpoint mismatch")
    out = []
    both_pass = True
    for side,fr in zip('ab',(a,b)):
        x = center.copy()
        x[target] = exact(fr.z[k])
        margins = model.branch(h, x, fr, EH, EX)
        require(all(m[2] > GUARD for m in margins),case+" observed winner unresolved")
        passed = bool(common and all(m[1] > GUARD for m in margins))
        both_pass &= passed
        for j,lower,obs in margins:
            out.append(dict(pair=case,estimator='native' if native else 'continuous',side=side,
                            target=k,winner=cl.refs[fr.w],rival=cl.refs[j],common=int(common),
                            separation_h_upper=ceil64(difference_h),separation_x_upper=ceil64(difference_x),
                            observed_margin_lower=floor64(obs),ball_margin_lower=floor64(lower),
                            branch_certified=int(passed),native_exact=int(bool(exact_obs))))
    require(both_pass == native_primary if native else both_pass,case+" primary endpoint mismatch")
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('reproduced'))
    parser.add_argument('--continuous-only', action='store_true',
                        help='Check the 26 fine-grid pairs and write separate continuous-only tables.')
    parser.add_argument('--export-models',type=Path,help='write recomputed gallery arrays to a fresh NPZ file and exit')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models={'Drexel_continuous':Smooth(FullScore),'KTH_continuous':gallery(True, FullScore),'Drexel_native':Classifier(FullScore)}
    if args.export_models is not None:
        params={key+'_'+name:arr for key,cl in models.items() for name,arr in model_arrays(cl).items()}
        with args.export_models.open('xb') as f:
            np.savez_compressed(f,**params)
        return
    archive_path=Path(__file__).resolve().parent/'inputs/image_galleries.npz'
    with np.load(archive_path,allow_pickle=False) as file:
        archive={k:file[k] for k in file.files}
    differences=[]
    records = []
    source = ROOT/'jws_lumi/results'
    for collection,folder in [('Drexel',source/'continuous'),('KTH',ROOT/'external/results')]:
        key=collection+'_continuous'
        cl=models[key]
        frozen=Frozen(cl,archive,key)
        differences.append(dict(gallery=key,max_coefficient_difference=frozen.coefficient_difference))
        paths = sorted(p for p in folder.glob('*_projected.npz') if not p.name.startswith('Bark_'))
        require(len(paths)==(17 if collection=='Drexel' else 9),"retained panel size")
        for p in paths:
            record = pd.read_csv(p.with_suffix('.csv')).iloc[0]
            with np.load(p,allow_pickle=False) as data:
                rows = audit_pair(cl,frozen,[data[c] for c in 'ab'],int(record.target),p.stem,False,False,True)
            require(rows[0]['winner']==record.smooth_a and rows[-1]['winner']==record.smooth_b, p.name+" archived labels")
            for row in rows:
                row.update(collection=collection)
            records.extend(rows)
        print(collection,len(paths),"continuous pairs enclosed",flush=True)
    if args.continuous_only:
        pd.DataFrame(records).to_csv(args.out/'continuous_image_margins.csv', index=False)
        pd.DataFrame(differences).to_csv(args.out/'continuous_image_galleries.csv', index=False)
        print(len(records), "fine-grid winner/rival comparisons enclosed", flush=True)
        return
    key='Drexel_native'
    cl=models[key]
    frozen=Frozen(cl,archive,key)
    differences.append(dict(gallery=key,max_coefficient_difference=frozen.coefficient_difference))
    tab = pd.read_csv(source/'replay.csv')
    require(len(tab)==76,"native panel size")
    for item in tab.itertuples():
        folder = ROOT/'jws_lumi/work/natural_pairs' if item.centre=='lamp_initial' else source/'pairs'
        paths = [folder/f'{item.pair}_{c}.png' for c in 'ab']
        for p,digest in zip(paths,(item.hash_a,item.hash_b)):
            require(hashlib.sha256(p.read_bytes()).hexdigest()==digest,p.name+" digest")
        rows = audit_pair(cl,frozen,[decode(p) for p in paths],int(item.k),item.pair,True,bool(item.exact),bool(item.primary))
        require(rows[0]['winner']==item.label_a and rows[-1]['winner']==item.label_b,item.pair+" archived labels")
        for row in rows:
            row.update(collection='Drexel')
        records.extend(rows)
    pd.DataFrame(records).to_csv(args.out/'image_margins.csv',index=False)
    pd.DataFrame(differences).to_csv(args.out/'image_galleries.csv',index=False)
    print("Maximum rebuilt/frozen coefficient discrepancy:",max(d['max_coefficient_difference'] for d in differences))
    print("76 retained native pairs checked at their stated endpoints;",len(records),"rival rows",flush=True)


if __name__ == '__main__':
    main()
