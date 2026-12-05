"""Re-extract the original measured camera endpoints for both scores."""
import argparse, hashlib, os, sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


def setup(evidence, inputs, out):
    global ROOT, SRC, OUT, KTH, SMOOTH, LIGHTING, TABD, TABK
    ROOT,SRC,OUT=map(Path,(evidence,inputs,out))
    for name in ('jws_measure','jws_lumi','external','verification'):
        sys.path.insert(0,str(ROOT/name))
    os.environ.update(JWS_EVIDENCE=str(ROOT),JWS_ROOT=str(ROOT/'jws_measure'),JWS_LUMI=str(ROOT/'jws_lumi'))
    from vision import Lighting
    from smooth import Smooth
    import kth,torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    KTH,SMOOTH,LIGHTING=kth.gallery(True),Smooth(),Lighting
    TABD=pd.read_csv(SRC/'Drexel.csv')
    TABK=pd.read_csv(ROOT/'external/results/sources.csv').set_index(['specimen','scale','idx'])


def extract(task):
    import kth
    panel,spec=task
    rows=[];xx=[];hh=[];oo=[];labels=[]
    def record(fr,cl,geo,ori,lamp,sha,src,pixel):
        xx.append(np.concatenate((fr.f,fr.z)).astype(float));hh.append(np.asarray(fr.h,dtype=float))
        oo.append(fr.w);labels.append(str(cl.refs[fr.w]))
        rows.append(dict(panel=panel,specimen=spec,geometry=geo,primary_axis=ori,light=str(lamp),source=src,sha256=sha,decoded_sha256=hashlib.sha256(pixel.tobytes()).hexdigest()))
    if panel=='KTH':
        for scale in kth.SCALES:
            for pose,codes in enumerate(kth.POSES):
                for code in codes:
                    src=f'{spec}__{scale}_{code}.png';p=SRC/'KTH'/src
                    sha=hashlib.sha256(p.read_bytes()).hexdigest();r=TABK.loc[(spec,scale,code)]
                    assert r.sha256==sha
                    with Image.open(p) as im: pixel=kth.resize(np.asarray(im.convert('RGB')))
                    record(KTH.run(pixel),KTH,f'{scale}_{pose}',scale,code,sha,src,pixel)
    else:
        for angle in (15,30,45,60,75,90):
            t=TABD[(TABD.object==spec)&(TABD.angle==angle)];li=LIGHTING(t,SRC/'Drexel')
            for lamp in li.names:
                pixel=li.render(lamp,lamp,0,8)
                row=t[t.target==lamp].iloc[0]
                record(SMOOTH.run(pixel),SMOOTH,str(angle),angle,lamp,row.sha256,row.member,pixel)
    dest=OUT/'frames';dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/f'{panel}_{spec}.csv',index=False)
    np.savez_compressed(dest/f'{panel}_{spec}.npz',x=np.stack(xx),h=np.stack(hh),w=np.array(oo),label=np.array(labels))
    return len(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('evidence','inputs','out'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    dr=pd.read_csv(a.inputs/'Drexel.csv');kt=pd.read_csv(a.evidence/'external/results/sources.csv')
    tasks=[('Drexel',s) for s in sorted(set(dr.object)-{'Bark'})]+[('KTH',s) for s in sorted(set(kt.specimen))]
    assert len(tasks)==63
    with ProcessPoolExecutor(a.workers,mp_context=get_context('spawn'),initializer=setup,initargs=(a.evidence.resolve(),a.inputs.resolve(),a.out.resolve())) as pool:
        n=list(pool.map(extract,tasks))
    print(sum(n[:19]),sum(n[19:]),'original photos',flush=True)
    assert sum(n[:19])==1227 and sum(n[19:])==1584


if __name__=='__main__':main()
