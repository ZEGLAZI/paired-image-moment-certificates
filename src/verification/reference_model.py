"""Use the published gallery and query standardisation for the reference replay."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image

from reference_features import blocks, colour, transform, LEVELS
from image_bounds import Frozen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"jws_measure"))
from dataset import CKEYS, LKEYS
from model import Model, kernel, unit


class ReferenceModel:
    def __init__(self, root, key, gallery):
        self.continuous = key.endswith("_continuous")
        arrays = {name:gallery[key+"_"+name] for name in ("M","A","prior","names")}
        self.refs = arrays["names"]
        self.matrix, self.a, self.prior = arrays["M"], arrays["A"], arrays["prior"]
        self.bounds = Frozen.from_arrays(arrays)
        if key == "KTH_continuous":
            with np.load(root/"external/results/smooth.npz") as data:
                blocks_ref = {name:data[name] for name in data.files if name != "names"}
                names = data["names"]
        else:
            folder = root/"jws_measure"
            manifest = pd.read_csv(folder/"results/Drexel_manifest.csv")
            enrolled = manifest[manifest.role == "ref"].sort_values("object")
            names = enrolled.object.to_numpy()
            with np.load(folder/"results/Drexel_blocks.npz") as data:
                blocks_ref = {name:data[name][:len(names)].copy() for name in data.files}
            if self.continuous:
                # Only training-reference images enter this standardisation.
                for i,record in enumerate(enrolled.itertuples()):
                    with Image.open(folder/record.file) as im:
                        coefficients = transform(np.asarray(im.convert("RGB")))
                    for scale,(real,_) in enumerate(coefficients):
                        for level in LEVELS:
                            blocks_ref[f"C{scale}{level}"][i,-1]=colour(real,level,True)[:,-1].mean()
        if not np.array_equal(self.refs,names):
            raise ValueError(f"{key}: gallery label order mismatch")
        self.m = Model(blocks_ref,len(self.refs))

    def run(self, rgb):
        parts=blocks(rgb,self.continuous)
        e,p=self.m.rings(*(parts[k][None] for k in ("E7","E8","P")))
        angular=self.m.angular(e[0],self.m.angles(p[0]))
        lum=np.concatenate([self.m.pooled(k,parts[k]) for k in LKEYS])
        h=angular+0.5*(self.m.refs[0]@unit(lum))
        descriptors=np.stack([self.m.pooled(k,parts[k]) for k in CKEYS])
        f,z=descriptors[:,:7].ravel(),descriptors[:,7]
        x=np.concatenate((f,z))
        scores=kernel(h+self.matrix@unit(x))@self.a+self.prior
        raw=np.concatenate([parts[k].ravel() for k in ("E7","E8","P",*LKEYS)]+[parts[k][:7] for k in CKEYS])
        return SimpleNamespace(h=h,f=f,z=z,w=int(scores.argmax()),raw=raw)
