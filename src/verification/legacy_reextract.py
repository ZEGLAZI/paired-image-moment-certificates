"""Re-evaluate every retained image pair without stopping at the first discrepancy."""
import hashlib
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import torch

evidence = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(evidence / "verification"))
from balls import EH, EX, GUARD, vec, norm, ceil64, floor64, exact
from encoding import encoded_pair
import images

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def decode_png(array):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
    decoded = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    if not ok or decoded.dtype != array.dtype or not np.array_equal(decoded, array):
        raise ValueError("Lossless RGB round trip failed")
    return decoded

from image_bounds import margin_record

@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduced")/"platform",
                        help="Directory for all freshly evaluated decisions and gallery discrepancies.")
    report = parser.parse_args().out
    report.mkdir(parents=True, exist_ok=True)
    dataset = evidence / "jws_lumi/results"
    records, native, rebuild = [], [], []
    archived = pd.read_csv(evidence / "verification/results/precision_by_pair.csv",float_precision="round_trip")
    modes = [("original",None,False),("rgb8",8,False),("rgb16",16,False),
             ("symmetric8",8,True),("symmetric16",16,True)]
    with np.load(evidence / "verification/inputs/image_galleries.npz") as params:
        for panel, cl, folder in (("Drexel",images.Smooth(images.FullScore), dataset / "continuous"),
                                  ("KTH",images.gallery(True, images.FullScore),evidence / "external/results")):
            model = images.Frozen(cl,params,panel+"_continuous")
            rebuild.append((panel+"_continuous",model.coefficient_difference))
            for path in sorted(folder.glob("*_projected.npz")):
                if path.name.startswith("Bark_"):
                    continue
                meta = pd.read_csv(path.with_suffix(".csv")).iloc[0]
                with np.load(path) as pair:
                    a,b = pair["a"],pair["b"]
                if not (np.array_equal(a[:,:,0]+a[:,:,1],b[:,:,0]+b[:,:,1]) and np.array_equal(a[:,:,2],b[:,:,2])):
                    raise ValueError(f"{path.name}: construction invariants")
                for label,bits,symmetric in modes:
                    arr = encoded_pair(a,b,bits,symmetric)
                    if bits:
                        arr = [decode_png(im) for im in arr]
                    case = margin_record(model,cl,arr,int(meta.target))
                    old = archived[(archived.panel==panel)&(archived.specimen==meta["object"])&(archived.encoding==label)].iloc[0]
                    records.append(dict(panel=panel, specimen=meta["object"], encoding=label,
                                        archived_certified=old.certified, archived_winner_a=old.winner_a,
                                        archived_winner_b=old.winner_b, archived_h=old.separation_h_upper,
                                        archived_colour=old.separation_colour_upper,
                                        archived_ball=old.worst_ball_margin_lower,**case))
            print(panel, "encoded pair comparison complete", flush=True)
        cl = images.Classifier(images.FullScore)
        model = images.Frozen(cl,params,"Drexel_native")
        rebuild.append(("Drexel_native", model.coefficient_difference))
        for row in pd.read_csv(dataset/"replay.csv").itertuples():
            folder = evidence/"jws_lumi/work/natural_pairs" if row.centre=="lamp_initial" else dataset/"pairs"
            files = [folder/f"{row.pair}_{side}.png" for side in "ab"]
            if [hashlib.sha256(f.read_bytes()).hexdigest() for f in files] != [row.hash_a,row.hash_b]:
                raise ValueError(row.pair)
            case = margin_record(model, cl, [images.decode(f) for f in files], int(row.k), native=True)
            native.append(dict(pair=row.pair, archived_certified=int(row.primary), archived_exact=int(row.exact),
                               archived_winner_a=row.label_a, archived_winner_b=row.label_b,**case))
    differences = 0
    for rows, fn in ((records,"encoding"),(native,"native")):
        tab = pd.DataFrame(rows)
        tab.to_csv(report / (fn+".csv"), index=False, lineterminator="\n")
        ordered = (tab.winner_a == tab.archived_winner_a) & (tab.winner_b == tab.archived_winner_b)
        mismatch = (tab.certified != tab.archived_certified) | ((tab.archived_certified == 1) & ~ordered)
        if fn == "native":
            mismatch |= tab.exact != tab.archived_exact
        wrong = tab[mismatch]
        print(fn,len(tab),"rows differing in certification, archived positive winners or native exactness",len(wrong),flush=True)
        differences += len(wrong)
        if len(wrong):
            print(wrong.to_string(index=False),flush=True)
    pd.DataFrame(rebuild,columns=["gallery","max_coefficient_difference"]).to_csv(report/"galleries.csv",index=False)
    print(rebuild)
    if differences:
        raise SystemExit(f"{differences} certificate decisions differ from the archive; see the per-pair files.")

if __name__ == "__main__":
    main()
