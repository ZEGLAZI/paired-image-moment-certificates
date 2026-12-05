"""Fixed protocol for held-out materials. Input: manifest and public calibrated EXRs."""
import hashlib,itertools,sys
import cv2,numpy as np,pandas as pd,torch
from scan import scan
from chroma import Tangents
from vision import ROOT,JWS,Classifier,Lighting
from certificate import check
OUT=ROOT/'results'/'confirmation';OUT.mkdir(exist_ok=True,parents=True)
PAIRS=ROOT/'results'/'pairs';PAIRS.mkdir(exist_ok=True,parents=True)

def output_png(path,x):
    assert cv2.imwrite(str(path),np.ascontiguousarray(x[:,:,::-1]));back=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)[:,:,::-1];assert np.array_equal(back,x)

def select(obj,tab,cl):
    for angle in (60,30,75,15,45,90):
        li=Lighting(tab[(tab.object==obj)&(tab.angle==angle)],ROOT/'work/sources')
        cache={k:cl.run(li.render(k,k,0,8)).w for k in li.names}
        if angle==60:default=li
        pairs=[(a,b) for a,b in itertools.combinations(li.names,2) if cache[a]!=cache[b]]
        pairs.sort(key=lambda p:hashlib.sha256(f'{obj}|{angle}|{p[0]}|{p[1]}'.encode()).digest())
        if pairs:return angle,li,pairs
    return 60,default,[]

def bracket(li,cl,a,b,bits,steps):
    l,r=0.,1.;ia=li.render(a,b,l,bits);ib=li.render(a,b,r,bits);fa,fb=cl.run(ia),cl.run(ib)
    if fa.w==fb.w:return None
    for _ in range(steps):
        t=(l+r)/2;ii=li.render(a,b,t,bits);ff=cl.run(ii)
        if ff.w==fa.w:l=t;ia,fa=ii,ff
        else:r=t;ib,fb=ii,ff
    return l,r,ia,ib,fa,fb

def execute(obj,tab,cl):
    angle,li,pairs=select(obj,tab,cl);a,b=pairs[0] if pairs else ('main','main');base_exp=li.exposure
    rows=[];runs=[];opt=[];selected=[]
    def record(target,x,y,q,extra):
        key=(int(q['primary'] and q['exact']),int(q['primary']),int(q['exact']),int(q.get('target_hit',0)),min(q['margin_a'],q['margin_b']))
        if target and key<=target[0]:return
        target[:]=[key,x,y,dict(**extra,**q)]
    for name,bits in [('original',8),('mixture',8),('mixture',16)]:
        br=bracket(li,cl,a,b,bits,20) if name=='mixture' and pairs else None
        t=(br[0]+br[1])/2 if br else .5 if name=='mixture' and pairs else 0.
        ca,cb=(a,b) if name=='mixture' and pairs else ('main','main');img=li.render(ca,cb,t,bits);tan=Tangents(img,cl)
        common=dict(object=obj,angle=angle,bits=bits,centre=name,light_a=ca,light_b=cb,light_t=t,bracketed=int(br is not None))
        for method in ('projected','gradient'):
            chosen=[]
            for k in range(3,9):
                def save(x,y,q):record(chosen,x,y,q,common)
                initial,roots=scan(img,tan,cl,method,k,save);runs.append(dict(**common,method=method,target=k,brackets=len(roots),had_direction=int(tan.direction(k) is not None)))
                rows.extend(dict(**common,**q) for q in initial+roots)
            if chosen:
                _,x,y,q=chosen;prefix=f'{obj}_{name}_{bits}_{method}';output_png(PAIRS/(prefix+'_a.png'),x);output_png(PAIRS/(prefix+'_b.png'),y);selected.append(dict(pair=prefix,**q))
        del tan
    for bits in (8,16):
        chosen=[]
        for la,lb in pairs[:2]:
            for gain in (.8,.92,1.08,1.20):
                li.exposure=base_exp/gain
                br=bracket(li,cl,la,lb,bits,25);base=dict(object=obj,angle=angle,bits=bits,centre='lamps',light_a=la,light_b=lb,gain=gain,crossing=int(br is not None))
                if not br:opt.append(base);continue
                l,r,ia,ib,fa,fb=br;q=check(fa,fb,cl);q.update(label_a=cl.refs[fa.w],label_b=cl.refs[fb.w],t0=l,t1=r)
                opt.append(dict(**base,**q))
                if q['primary'] or q['exact']:record(chosen,ia,ib,q,base)
        li.exposure=base_exp
        if chosen:
            _,x,y,q=chosen;prefix=f'{obj}_lamps_{bits}';output_png(PAIRS/(prefix+'_a.png'),x);output_png(PAIRS/(prefix+'_b.png'),y);selected.append(dict(pair=prefix,**q))
    for label,recordset in [('runs',runs),('scans',rows),('lamp',opt),('selected',selected)]:pd.DataFrame(recordset).to_csv(OUT/f'{obj}_{label}.csv',index=False)
    print(obj,angle,len(rows),len(selected),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);tab=pd.read_csv(ROOT/'work/exposures.csv');cl=Classifier()
    for obj in sorted(set(tab.object)-{'Bark'})[int(sys.argv[1])::int(sys.argv[2])]:execute(obj,tab,cl)
