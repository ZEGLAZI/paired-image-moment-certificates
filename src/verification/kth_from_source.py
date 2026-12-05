"""Rebuild the nine retained KTH pairs from the provider's TAR and signed RGB edits."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from image_bounds import margin_record
from reference_model import ReferenceModel, ROOT
from reference_replay import MODES, METRICS, DECISIONS, round_trip, encoded_pair

GRID=2**20


def resize(image):
    return np.stack([np.asarray(Image.fromarray(image[:,:,i].astype(np.float32))
                                .resize((224,224),Image.Resampling.BICUBIC)) for i in range(3)],2)


def restore(images, t, delta):
    linear=[]
    same=images[0].shape==images[1].shape
    for image in images:
        v=image.astype(np.float64)/255
        radiance=np.where(v<=0.04045,v/12.92,((v+0.055)/1.055)**2.4)
        linear.append(radiance if same else resize(radiance).astype(np.float64))
    v=np.clip((1-t)*linear[0]+t*linear[1],0,1)
    gamma=np.where(v<=0.0031308,12.92*v,1.055*v**(1/2.4)-0.055)
    center=np.rint(resize(gamma).clip(0,1)*GRID).astype(np.int32)
    edit=np.stack((delta,-delta,np.zeros_like(delta)),2)
    a,b=center+edit,center-edit
    if any(v.min()<0 or v.max()>GRID for v in (a,b)):
        raise ValueError("RGB edit exceeds grid")
    return tuple(v.astype(np.float32)/GRID for v in (a,b))


def check(archive, evidence):
    folder=evidence/"verification/kth_source"
    records=json.loads((folder/"recipes.json").read_text(encoding="utf-8"))
    members={src["member"]:src["sha256"] for case in records for src in case["sources"]}
    source={}
    with tarfile.open(archive,mode="r|*") as tar:
        for info in tar:
            name=info.name.removeprefix("./")
            if name in members and info.isfile():
                data=tar.extractfile(info).read()
                if hashlib.sha256(data).hexdigest()!=members[name]:
                    raise ValueError(name+" source digest mismatch")
                with Image.open(io.BytesIO(data)) as im:
                    source[name]=np.asarray(im.convert("RGB"))
                if len(source)==len(members):
                    break
    if set(members)!=set(source):
        raise ValueError("Missing source members: "+str(sorted(set(members)-set(source))))
    with np.load(evidence/"verification/inputs/image_galleries.npz") as fitted:
        cl=ReferenceModel(evidence,"KTH_continuous",fitted)
    with (evidence/"verification/reference_results/encoding.csv").open(encoding="utf-8",newline="") as f:
        expected={(r["specimen"],r["encoding"]):r for r in csv.DictReader(f) if r["panel"]=="KTH"}
    if len(records)!=9 or len(expected)!=45:
        raise ValueError("Incomplete KTH panel")
    for case in records:
        specimen=case["specimen"]
        with np.load(folder/(specimen+".npz")) as f:
            delta=f["delta"].astype(np.int32)
        pair=restore([source[s["member"]] for s in case["sources"]],case["t"],delta)
        if [hashlib.sha256(im.astype("<f4").tobytes()).hexdigest() for im in pair]!=case["sha256"]:
            raise ValueError(specimen+": reconstructed RGB arrays differ from the retained pair")
        for encoding,bits,symmetric in MODES:
            arr=encoded_pair(*pair,bits,symmetric)
            if bits:
                arr=[round_trip(im) for im in arr]
            row=margin_record(cl.bounds,cl,arr,case["target"])
            ref=expected[specimen,encoding]
            for key in DECISIONS:
                if str(row[key])!=ref[key]:
                    raise ValueError(f"{specimen}/{encoding}: {key} mismatch")
            for key in METRICS:
                if not np.isclose(row[key],float(ref[key]),rtol=1.e-9,atol=2.e-12):
                    raise ValueError(f"{specimen}/{encoding}: {key} mismatch")
        print(specimen+" verified from source in five encodings",flush=True)
    print("Reconstructed 18 RGB endpoints and matched 45 KTH outcomes.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path,help="Provider's KTH-TIPS2-b colour TAR archive")
    p.add_argument("--evidence",type=Path,default=ROOT,help="Directory containing the extracted S1 archive.")
    args=p.parse_args()
    with threadpool_limits(limits=1):
        check(args.archive,args.evidence.resolve())
