"""Calibrate the acquisition interface, then audit held-out original exposures."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from camera import JWS, Proto
from enclose import Real, exact, vec, norm, off, diff, mid, shifted, down, up, GUARD, EH, EX, certify_segment


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--enrolment',type=int,choices=(1,8),default=8);args=p.parse_args();d=args.folder;cal_bursts=(1,4) if args.enrolment==8 else (4,)
    loc=pd.read_csv(d/'locations.csv').set_index(['instance','ordinal','region']);valid=loc[loc.reason=='ok'].feature_index.to_dict()
    with np.load(d/'features.npz') as f:x,h,old=f['x'],f['h'],f['w']
    def mark(inst1,ord1,inst2,ord2,r):
        a=valid.get((inst1,ord1,r));b=valid.get((inst2,ord2,r))
        if a is None or b is None:return None
        return a,b,float(np.max(abs(h[b]-h[a]))/2),float(np.linalg.norm(x[b]-x[a])/2)
    parity=lambda r:(r//8+r%8)%2
    calibration=[];held=[]
    for r in range(48):
        group=calibration if parity(r)==0 else held
        for i in (cal_bursts if parity(r)==0 else (2,3,5,6)):
            vals=mark(i,1,i,2,r)
            if vals:group.append(dict(region=r,burst=i,a=vals[0],b=vals[1],half_h=vals[2],half_x=vals[3]))
    ca=pd.DataFrame(calibration);ca.to_csv(d/'calibration.csv',index=False)
    if ca.empty:
        assert len(held)==0
        (d/'burst_summary.json').write_text(json.dumps(dict(enrolment=args.enrolment,eligible_calibration=0,planned_calibration=24*len(cal_bursts),eligible_held_repeats=0,planned_held_repeats=96,eligible_cross_light_pairs=0,planned_cross_light_pairs=96,status='not evaluable under local registration criterion'),indent=2)+'\n', encoding='utf-8', newline='\n');return
    eh=float(np.quantile(ca.half_h,.95,method='higher'));ex=float(np.quantile(ca.half_x,.95,method='higher'))
    frozen=dict(eligible=len(ca),planned=24*len(cal_bursts),epsilon_h=eh,epsilon_x=ex,epsilon_h_hex=eh.hex(),epsilon_x_hex=ex.hex(),method='empirical_order_statistic_higher',joint=int(((ca.half_h<=eh)&(ca.half_x<=ex)).sum()))
    freeze=(json.dumps(frozen,indent=2)+'\n').encode();out=d/'radii.json'
    if out.exists():assert out.read_bytes()==freeze
    else:out.write_bytes(freeze)
    fw=hashlib.sha256(freeze).hexdigest();repeats=pd.DataFrame(held);repeats['joint']=(repeats.half_h<=eh)&(repeats.half_x<=ex);repeats.to_csv(d/'held_repeats.csv',index=False)
    rows=[];pa=[];stats=[]
    with np.load(d/'models.npz') as f:models=[('JWS',JWS(f,'SIDD')),('Prototype',Proto(f))]
    hv=list(map(vec,h));xv=list(map(vec,x))
    for name,base in models:
        rm=Real(base);frames=[rm.prep(hh,xx) for hh,xx in zip(hv,xv)];wins=np.array([base.score(hh,xx).argmax() for hh,xx in zip(h,x)])
        if name=='JWS':assert np.array_equal(old,wins)
        assert all(rm.minimum(w,f)>0 for w,f in zip(wins,frames));ok=total=0
        for r in [r for r in range(48) if parity(r)==1]:
            for i in (2,3,5,6):
                for order in (1,2):
                    idx=valid.get((i,order,r))
                    if idx is not None:total+=1;ok+=int(wins[idx]==r)
            for low,high,level in ((2,5,'N'),(3,6,'H')):
                for order in (1,2):
                    v=mark(low,order,high,order,r)
                    if v is None:continue
                    a,b,_,_=v;wa,wb=map(int,(wins[a],wins[b]));eligible=wa!=wb and r in (wa,wb)
                    pa.append(dict(model=name,region=r,level=level,ordinal=order,a=a,b=b,wa=wa,wb=wb,switch=wa!=wb,correct_error=eligible))
                    if not eligible:continue
                    ha,hb,xa,xb=hv[a],hv[b],xv[a],xv[b];hc,xc=mid(ha,hb),mid(xa,xb);dh=max(abs(q) for q in diff(ha,hb))/2
                    for t in range(9):
                        k=63+t;dx=norm(off(diff(xa,xb),k))/2
                        branches=[(xx,w) for xx,w in ((xa,wa),(xb,wb))];cross=[]
                        for source,other,w in ((frames[a],xb,wb),(frames[b],xa,wa)):
                            kernel=rm.kernels(rm.hybrid(source,k,other[k]));cross.extend(rm.margin(w,j,kernel) for j in range(len(base.labels)) if j!=w)
                        neg=any(q<0 for q in cross);assert neg or all(q>GUARD for q in cross)
                        o=dict(model=name,region=r,level=level,ordinal=order,a=a,b=b,target=t,rival=wb if wa==r else wa,corner=int(not neg))
                        for label,rh,rx in [('fixed',EH,EX),('calibrated',exact(eh),exact(ex))]:
                            inside=bool(dh<=rh and dx<=rx);assert inside or dh>rh or dx>rx
                            o[label+'_overlap']=inside
                            if not inside:state='disjoint'
                            elif neg:state='refuted_at_endpoint'
                            else:
                                vals=[rm.affine(hc,shifted(xc,k,xx[k]),rx,w,k) if name=='Prototype' else rm.verify_direction(hc,shifted(xc,k,xx[k]),rh,rx,w) for xx,w in branches]
                                if all(v is not None and v>GUARD for v in vals):state='certified'
                                else:state='unresolved'
                                if name=='Prototype' and state=='unresolved':
                                    exactvals=[rm.margin(w,j,shifted(xc,k,xx[k]))-rx*norm(off(rm.delta[w,j],k)) for xx,w in branches for j in range(len(base.labels)) if w!=j]
                                    if any(q<0 for q in exactvals):state='refuted_by_affine_minimum'
                            o[label]=state
                        o['segment']='refuted_at_endpoint' if neg else certify_segment(rm,ha,hb,xa,xb,k,(wa,wb))[0];rows.append(o)
        stats.append(dict(model=name,test_correct=ok,eligible_frames=total,planned_frames=192))
    pa=pd.DataFrame(pa);tb=pd.DataFrame(rows);pa.to_csv(d/'test_pairs.csv',index=False);tb.to_csv(d/'test_targets.csv',index=False)
    out=dict(radii_sha256=fw,calibration=frozen,repeat_observed=len(repeats),repeat_planned=96,repeat_joint=int(repeats.joint.sum()),models=[])
    for v in stats:
        p=pa[pa.model==v['model']];t=tb[tb.model==v['model']] if len(tb) else tb
        v.update(pairs=len(p),switches=int(p.switch.sum()),correct_error=int(p.correct_error.sum()),targets=len(t))
        for name in ('fixed','calibrated','segment'):
            tally=t[name].value_counts().to_dict() if len(t) else {};v[name]=tally
            pos=t[t[name].isin(['certified','yes'])] if len(t) else t
            v[name+'_repeat_both_ordinals']=0;v[name+'_repeat_both_levels_and_ordinals']=0
            if len(pos):
                counts=pos.groupby(['region','rival','target','level']).ordinal.nunique();twice=counts[counts==2].reset_index();v[name+'_repeat_both_ordinals']=int(twice.region.nunique());v[name+'_repeat_both_levels_and_ordinals']=int(twice.groupby(['region','rival','target']).level.nunique().loc[lambda s:s==2].reset_index().region.nunique())
        out['models'].append(v)
    (d/'burst_summary.json').write_text(json.dumps(out,indent=2)+'\n', encoding='utf-8', newline='\n');print(json.dumps(out,indent=2))

if __name__=='__main__':main()
