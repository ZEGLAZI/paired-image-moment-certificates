"""Re-extract the 130 encoding cases and 76 tabulated-estimator pairs from RGB."""
import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from encoding import encoded_pair
from image_bounds import margin_record
from reference_model import ReferenceModel, ROOT

MODES = (("original",None,False),("rgb8",8,False),("rgb16",16,False),
         ("symmetric8",8,True),("symmetric16",16,True))
DECISIONS = ("winner_a","winner_b","certified","common","exact","raw_equal","other_shapes_equal")
METRICS = ("h_upper","colour_upper","min_observed_lower","min_ball_lower")


def decode(path):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError(f"Unable to decode RGB PNG {path}")
    return np.ascontiguousarray(a[:,:,::-1])


def round_trip(a):
    ok,buffer = cv2.imencode(".png",np.ascontiguousarray(a[:,:,::-1]))
    if not ok:
        raise ValueError("RGB PNG encoding failed")
    b = cv2.imdecode(buffer,cv2.IMREAD_UNCHANGED)[:,:,::-1]
    if a.dtype != b.dtype or not np.array_equal(a,b):
        raise ValueError("Lossless RGB round trip failed")
    return np.ascontiguousarray(b)


def write_rows(path, rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(name, expected, actual, keys):
    a=pd.read_csv(expected/name,float_precision="round_trip",keep_default_na=False).set_index(keys).sort_index()
    b=pd.read_csv(actual/name,float_precision="round_trip",keep_default_na=False).set_index(keys).sort_index()
    if not a.index.is_unique or not b.index.is_unique or not a.index.equals(b.index) or list(a)!=list(b):
        raise ValueError(f"{name}: case identities or columns differ")
    for column in a:
        if column in (*METRICS,"bound","observed"):
            # Only for comparing two numerical reports. Certification always uses
            # Arb enclosures and the original exact tolerances and decision guard.
            equal=np.isclose(a[column],b[column],rtol=1.e-9,atol=2.e-12)
        else:
            equal=a[column]==b[column]
        if not np.all(equal):
            raise ValueError(f"{name}: {column} differs at {b.index[np.flatnonzero(~equal)[0]]}")
    print(f"Matched {len(b)} rows in {name}",flush=True)


def evaluate(root, output):
    results, native, rivals = [], [], []
    initial=pd.read_csv(root/"verification/results/precision_by_pair.csv").set_index(["panel","specimen","encoding"])
    if len(initial)!=130 or not initial.index.is_unique:
        raise ValueError("Expected 130 distinct encoding records")
    with np.load(root/"verification/inputs/image_galleries.npz",allow_pickle=False) as gallery:
        for panel,folder,count in (("Drexel",root/"jws_lumi/results/continuous",17),("KTH",root/"external/results",9)):
            cl=ReferenceModel(root,panel+"_continuous",gallery)
            paths=sorted(p for p in folder.glob("*_projected.npz") if not p.name.startswith("Bark_"))
            if len(paths)!=count:
                raise ValueError(f"{panel}: wrong number of retained pairs")
            for path in paths:
                meta=pd.read_csv(path.with_suffix(".csv")).iloc[0]
                with np.load(path,allow_pickle=False) as data:
                    a,b=data["a"],data["b"]
                if not (np.array_equal(a[:,:,0]+a[:,:,1],b[:,:,0]+b[:,:,1]) and np.array_equal(a[:,:,2],b[:,:,2])):
                    raise ValueError(f"{path.name}: channel construction mismatch")
                for label,bits,symmetric in MODES:
                    value=encoded_pair(a,b,bits,symmetric)
                    if bits:
                        value=[round_trip(im) for im in value]
                    details=[]
                    target=int(meta.target)
                    result=margin_record(cl.bounds,cl,value,target,details=details if bits is None else None)
                    ref=initial.loc[(panel,meta["object"],label)]
                    results.append(dict(panel=panel,specimen=meta["object"],encoding=label,target=target,
                                        **result,archived_certified=int(ref.certified),
                                        archived_winner_a=ref.winner_a,archived_winner_b=ref.winner_b))
                    rivals.extend(dict(panel=panel,pair=path.stem,**r) for r in details)
            print(f"{panel}: re-extracted {count} pairs in five encodings",flush=True)
        cl=ReferenceModel(root,"Drexel_native",gallery)
        trials=pd.read_csv(root/"jws_lumi/results/replay.csv")
        if len(trials)!=76 or not trials.pair.is_unique:
            raise ValueError("Expected 76 distinct native wavelet pairs")
        for row in trials.itertuples():
            folder=root/"jws_lumi"/("work/natural_pairs" if row.centre=="lamp_initial" else "results/pairs")
            pair=[]
            for side,digest in zip("ab",(row.hash_a,row.hash_b)):
                path=folder/f"{row.pair}_{side}.png"
                if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                    raise ValueError(f"{path.name}: source digest mismatch")
                pair.append(decode(path))
            result=margin_record(cl.bounds,cl,pair,int(row.k),native=True)
            native.append(dict(pair=row.pair,target=int(row.k),**result,archived_certified=int(row.primary),
                               archived_exact=int(row.exact),archived_winner_a=row.label_a,archived_winner_b=row.label_b))
    if len(rivals)!=1420 or len(results)!=130:
        raise ValueError("Incomplete panel of pairs or rival comparisons")
    write_rows(output/"encoding.csv",results)
    write_rows(output/"native.csv",native)
    write_rows(output/"fine_grid_rivals.csv",rivals)
    for panel in ("Drexel","KTH"):
        print(panel,{label:sum(r["certified"] for r in results if r["panel"]==panel and r["encoding"]==label)
                     for label,_,_ in MODES},flush=True)
    print("Tabulated-estimator certificates:",sum(r["certified"] for r in native),"/",len(native),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,default=ROOT,help="Directory containing extracted S1 and S2.")
    p.add_argument("--out",type=Path,default=Path("reproduced/reference"))
    p.add_argument("--measure-only",action="store_true",help="Measure all rows without comparing them to the published reference tables.")
    args=p.parse_args()
    expected=args.evidence.resolve()/"verification/reference_results"
    if args.out.resolve()==expected.resolve():
        p.error("Choose an output directory separate from the published reference tables")
    args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        evaluate(args.evidence.resolve(),args.out)
    if not args.measure_only:
        compare("encoding.csv",expected,args.out,["panel","specimen","encoding"])
        compare("native.csv",expected,args.out,["pair"])
        compare("fine_grid_rivals.csv",expected,args.out,["panel","pair","side","rival"])


if __name__=="__main__":
    main()
