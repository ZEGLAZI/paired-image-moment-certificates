"""Optional extraction of the archived camera interfaces and final masks from source photos."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from PIL import Image
from balls import require, evidence_root

ROOT=evidence_root()
os.environ['JWS_LUMI']=str(ROOT/'jws_lumi')
os.environ['JWS_ROOT']=str(ROOT/'jws_measure')
sys.path.insert(0,str(ROOT/'external'))
from kth import gallery, resize, rid
from vision import Classifier, Lighting
from acquire import recognize, cost
import torch


def save_frames(cl,items,target):
    data=dict(ref=np.asarray(cl.refs,dtype=str),A=cl.m.A,prior=cl.m.prior,F=cl.g.F,U=cl.g.U,lo=cl.g.low,hi=cl.g.high)
    data.update({f'codes{k}':cl.g.codes[k] for k in range(9)})
    rows=[]
    for key,pixels,winner,wcost,gcost in items:
        f=cl.run(pixels)
        require(cl.refs[f.w]==winner,"source image label mismatch: "+key)
        masks=[]
        for mode,expected in [('witness',wcost),('gradient',gcost)]:
            y,reads,_=recognize(cl.g,f.h,f.v,f.n2,lambda k:f.z[k],mode)
            require(y==f.w and cost(reads)[0]==expected,"source acquisition trace mismatch: "+key)
            masks.append(sum(1<<int(k) for k in reads))
        rows.append((key,f.w,masks,f.h,f.f,f.z,f.v,f.n2))
    names=('query','winner','mask','h','f','beta','v','norm2')
    data.update({name:np.asarray(values) for name,values in zip(names,zip(*rows))})
    np.savez_compressed(target,**data)
    print(target.name,len(rows),"recorded images re-extracted",flush=True)


def drexel_inputs(folder):
    tab=pd.read_csv(ROOT/'jws_lumi/work/exposures.csv')
    rows=pd.concat([pd.read_csv(p) for p in sorted((ROOT/'jws_lumi/results/use').glob('*.csv'))])
    for (spec,angle),sub in rows[rows.lamp!='main'].groupby(['object','angle']):
        lights=Lighting(tab[(tab.object==spec)&(tab.angle==angle)],folder)
        for r in sub.itertuples():
            yield f'{spec}|{angle}|{r.lamp}',lights.render(r.lamp,r.lamp,0,8),r.winner,r.witness,r.gradient


def kth_inputs(folder):
    for p in sorted((ROOT/'external/results').glob('*_observed.csv')):
        for r in pd.read_csv(p).itertuples():
            key=rid(r.specimen,r.scale,r.light)
            with Image.open(folder/(key+'.png')) as im:
                pixels=resize(np.asarray(im.convert('RGB')))
            yield key,pixels,r.winner,r.witness,r.gradient


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('collection',choices=['Drexel','KTH'])
    parser.add_argument('sources',type=Path,help='Drexel EXR tree or extracted KTH input PNG directory')
    parser.add_argument('--out',type=Path,default=Path('reproduced'))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        if args.collection=='Drexel':
            save_frames(Classifier(),drexel_inputs(args.sources),args.out/'camera_Drexel.npz')
        else:
            save_frames(gallery(False),kth_inputs(args.sources),args.out/'camera_KTH.npz')
