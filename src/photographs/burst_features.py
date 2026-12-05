"""Locate unwarped SIDD native-pixel samples and extract the enrolled descriptors."""
import argparse, hashlib, os, sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image


def sift_view(rgb, sift):
    height, width = rgb.shape[:2]
    scale = 1600 / max(height, width)
    sw, sh = round(width*scale), round(height*scale)
    gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
    keys, desc = sift.detectAndCompute(gray, None)
    return np.float32([key.pt for key in keys]), desc, np.diag([sw/width, sh/height, 1.]), (sw, sh)


def mapped(H, points):
    y = np.column_stack((points, np.ones(len(points)))) @ H.T
    return y[:, :2]/y[:, [2]]


def align(ref, current):
    points0, d0, scale0, size = ref
    points1, d1, scale1, _ = current
    matches = cv2.BFMatcher().knnMatch(d0, d1, k=2)
    good = [a for a, b in matches if a.distance < .75*b.distance]
    if len(good)<4: return None, (len(good),0,np.nan,0)
    p = points0[[a.queryIdx for a in good]]; q = points1[[a.trainIdx for a in good]]
    cv2.setRNGSeed(20261204)
    H, keep = cv2.findHomography(p, q, cv2.RANSAC, 2.)
    if H is None: return None, (len(good),0,np.nan,0)
    keep = keep.ravel().astype(bool); p,q = p[keep],q[keep]
    error = np.linalg.norm(mapped(H,p)-q, axis=1)
    quadrants = len(set((p[:,0]>=size[0]/2).astype(int) + 2*(p[:,1]>=size[1]/2).astype(int)))
    native = np.linalg.inv(scale1) @ H @ scale0
    return native/native[2,2],(len(good),len(error),float(np.median(error)),quadrants)


def gallery(crops):
    import kth, torch
    from shape_gate import FIXED, SHAPE
    transform = kth.build_transform(); cl = kth.Smooth.__new__(kth.Smooth); cl.tf = transform
    blocks = {}; keys=('E7','E8','P')+kth.LKEYS+kth.CKEYS
    with torch.inference_mode():
        for crop in crops:
            x=torch.from_numpy(crop.copy()).permute(2,0,1).contiguous().float()[None]/255
            image=kth.ImageBlocks(x,transform)
            parts=[*image.rings_grid(),*[kth.stage(image,k) for k in kth.LKEYS+kth.CKEYS]]
            adjusted={k:kth.smooth_logs(r).mean() for k,r in zip(kth.CKEYS,kth.raw_ratios(crop,cl))}
            for k,raw in zip(keys,parts):
                values=raw[0].copy()
                if k in adjusted:values[-1]=adjusted[k]
                blocks.setdefault(k,[]).append(values)
    raw={k:np.stack(values) for k,values in blocks.items()};cl.refs=np.array([f'R{i:02}' for i in range(len(crops))]);cl.m=kth.Model(raw,len(crops));cl.g=kth.Native(cl.m)
    standard=np.concatenate([cl.m.normal(k,raw[k]) for k in kth.CKEYS],axis=1)
    return cl,np.column_stack((standard[:,FIXED],standard[:,SHAPE])).astype(float)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('evidence','photos','out'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--enrolment',type=int,choices=(1,8),default=8);a=parser.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    for name in ('jws_measure','jws_lumi','external'):sys.path.insert(0,str(a.evidence.resolve()/name))
    os.environ.update(JWS_EVIDENCE=str(a.evidence.resolve()),JWS_ROOT=str(a.evidence.resolve()/'jws_measure'),JWS_LUMI=str(a.evidence.resolve()/'jws_lumi'))
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    manifest=pd.read_csv(a.photos/'manifest.csv');assert len(manifest)==14 and manifest.sha256.nunique()==14
    manifest.to_csv(a.out/'source_frames.csv',index=False)
    def load(row):
        path=a.photos/row['name'];assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        with Image.open(path) as im:return np.asarray(im.convert('RGB'))
    refrow=manifest[(manifest.instance==a.enrolment)&(manifest.ordinal==1)].iloc[0];reference=load(refrow)
    height,width=reference.shape[:2];points=np.array([(round((c+.5)*width/8),round((r+.5)*height/6)) for r in range(6) for c in range(8)])
    side=112;refcrops=[reference[y-side:y+side,x-side:x+side] for x,y in points]
    cl,proto=gallery(refcrops);np.savez_compressed(a.out/'models.npz',SIDD_continuous_M=np.column_stack((cl.g.F,cl.g.U)),SIDD_continuous_A=cl.m.A,SIDD_continuous_prior=cl.m.prior,SIDD_continuous_names=cl.refs,prototypes=proto,labels=cl.refs)
    reg=[];locations=[];xs=[];hs=[];winners=[];sift=cv2.SIFT_create(nfeatures=6000);ref=sift_view(reference,sift)
    offsets=np.array([[-side,-side],[-side,side-1],[side-1,-side],[side-1,side-1]])
    for record in manifest.to_dict('records'):
        enroll=record['name']==refrow['name'];rgb=reference if enroll else load(record)
        H,stats=(np.eye(3),(len(ref[0]),len(ref[0]),0.,4)) if enroll else align(ref,sift_view(rgb,sift))
        matches,n,median,q=stats;passed=H is not None and n>=40 and median<=1.25 and q>=3
        reg.append(dict(instance=record['instance'],ordinal=record['ordinal'],matches=matches,inliers=n,median_px=median,quadrants=q,accepted=int(passed),**{f'h{i}':v for i,v in enumerate(H.ravel() if H is not None else [np.nan]*9)}))
        for region,p in enumerate(points):
            pos=dict(instance=record['instance'],ordinal=record['ordinal'],region=region,feature_index=-1,reason='registration');locations.append(pos)
            if not passed:continue
            cp=mapped(H,p[None])[0];x,y=np.rint(cp).astype(int);shift=cp-p
            departure=float(np.linalg.norm(mapped(H,p+offsets)-(p+offsets)-shift,axis=1).max());pos.update(x=x,y=y,departure_px=departure)
            if x-side<0 or y-side<0 or x+side>rgb.shape[1] or y+side>rgb.shape[0]:pos['reason']='border';continue
            if departure>5:pos['reason']='local_deformation';continue
            crop=rgb[y-side:y+side,x-side:x+side];fr=cl.run(crop);pos.update(reason='ok',crop_sha256=hashlib.sha256(crop.tobytes()).hexdigest(),feature_index=len(xs))
            xs.append(np.r_[fr.f,fr.z]);hs.append(fr.h);winners.append(fr.w)
        print(record['name'],n,round(median,3),sum(x['reason']=='ok' for x in locations[-48:]),flush=True)
    pd.DataFrame(reg).to_csv(a.out/'registration.csv',index=False);pd.DataFrame(locations).to_csv(a.out/'locations.csv',index=False)
    np.savez_compressed(a.out/'features.npz',x=np.stack(xs),h=np.stack(hs),w=winners)

if __name__=='__main__':main()
