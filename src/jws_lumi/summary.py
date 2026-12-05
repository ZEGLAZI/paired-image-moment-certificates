"""Aggregate by material. Initial exposures are included even if no tested path crosses."""
import json
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
def tab(folder,pattern):
    fs=sorted(p for p in folder.glob(pattern) if p.stat().st_size>5)
    return pd.concat([pd.read_csv(x) for x in fs],ignore_index=True) if fs else pd.DataFrame()
def positive(q):
    return q.primary.fillna(0).eq(1)|q.exact.fillna(0).eq(1)
def study():
    C=R/'confirmation';D=R/'continuous';N=R/'natural';rr=tab(C,'*_runs.csv');x=tab(C,'*_scans.csv');lamps=tab(C,'*_lamp.csv')
    poses=tab(N,'*_poses.csv');ep=tab(N,'*_endpoints.csv');bounds=tab(N,'*_boundaries.csv');s=tab(D,'*_trials.csv');ab=tab(R/'covariance','*_trials.csv');s=pd.concat([s,ab],ignore_index=True);s=s[s.object!='Bark'];replay=pd.read_csv(R/'replay.csv')
    all_obj=set(poses.object);assert len(all_obj)==19 and set(rr.object)==all_obj;assert rr.shape[0]==19*3*2*6
    scen=[]
    for (name,bits,method),group in rr.groupby(['centre','bits','method']):
        d=x[(x.centre==name)&(x.bits==bits)&(x.method==method)]
        pos=d[positive(d)];prim=d[d.primary==1];exact=d[d.exact==1]
        scen.append(dict(centre=name,bits=bits,method=method,materials=group.object.nunique(),directions=int(group.had_direction.sum()),brackets=int(group.brackets.sum()),any_objects=pos.object.nunique(),primary_objects=prim.object.nunique(),exact_objects=exact.object.nunique(),target_primary_objects=prim[prim.k==prim.target].object.nunique(),robust_margin_objects=prim[prim.stable_margin==1].object.nunique(),both_objects=d[(d.primary==1)&(d.exact==1)].object.nunique(),first_objects=pos[pos.first_selected==1].object.nunique(),stop_objects=pos[pos.online_both_immediate==1].object.nunique(),first_stop_objects=pos[(pos.first_selected==1)&(pos.online_both_immediate==1)].object.nunique()))
    pd.DataFrame(scen).to_csv(R/'digital_by_material.csv',index=False)
    opt=[]
    for name,q in [('recorded',ep),('two_lamps',bounds)]+[(f'gain_{bits}',lamps[lamps.bits==bits]) for bits in (8,16)]:
        opt.append(dict(condition=name,attempts=len(q),crossings=int(q.class_switch.sum()),exact=int(q.exact.sum()),primary=int(q.primary.sum()),primary_objects=q[q.primary==1].object.nunique(),strict=int(q.strict.sum()),loose=int(q.loose.sum())))
    pd.DataFrame(opt).to_csv(R/'optical_summary.csv',index=False)
    cont=[];flags={}
    for m in ['projected','gradient','covariance']:
        q=s[s.method==m];yes=q[q.smooth_primary==1];strong=yes[yes.smooth_stable==1];flags[m]=set(yes.object)
        cont.append(dict(method=m,materials=len(all_obj),tested=q.object.nunique(),evaluated_pairs=len(q),switched=q[q.smooth_switch==1].object.nunique(),isolated=q[q.smooth_swap==1].object.nunique(),certified=len(flags[m]),strong=strong.object.nunique(),certified_fixed=yes[yes['mode']=='fixed'].object.nunique(),correct_one_side=sum(any(i in (r.smooth_a,r.smooth_b) for r in grp.itertuples()) for i,grp in yes.groupby('object'))))
    pd.DataFrame(cont).to_csv(R/'continuous_summary.csv',index=False)
    pa=flags['projected']-flags['gradient'];ga=flags['gradient']-flags['projected'];p=float(binomtest(len(pa),len(pa)+len(ga),.5).pvalue) if pa|ga else 1.
    cond=pd.DataFrame([dict(object=obj,projected=int(obj in flags['projected']),gradient=int(obj in flags['gradient']),covariance=int(obj in flags['covariance'])) for obj in sorted(all_obj)])
    cond.to_csv(R/'continuous_paired.csv',index=False)
    use=tab(R/'use','*.csv');assert len(use)==int(poses.lights.sum());u=use[use.lamp!='main']
    sources=pd.read_csv(ROOT/'work/exposures.csv');new=sources[(sources.object!='Bark') & (sources.target!='main')]
    old_hashes=set(pd.read_csv(ROOT.parent/'jws_measure'/'results'/'Drexel_manifest.csv').source_sha256)
    assert len(new)==new.sha256.nunique()==len(u) and not new.sha256.isin(old_hashes).any()
    stats=dict(poses=len(poses),frames=int(poses.lights.sum()),materials=len(all_obj),selected_pairs=len(replay),native_smooth_switched=int(replay.smooth_switch.sum()),native_smooth_certified=int(replay.smooth_primary.sum()),unique_nonmain=len(u),matching_previous_mains=int(use.duplicate_reference_query.sum()),observed_cost_free=int((u.witness_n==0).sum()),accuracy_correct=int(u.correct.sum()),paired_only_projected=len(pa),paired_only_gradient=len(ga),p_paired=p,projected_only_vs_covariance=len(flags['projected']-flags['covariance']),covariance_only_vs_projected=len(flags['covariance']-flags['projected']))
    (R/'summary.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats));print(pd.DataFrame(scen).to_string(index=False));print(pd.DataFrame(opt).to_string(index=False));print(pd.DataFrame(cont).to_string(index=False))
if __name__=='__main__':study()
