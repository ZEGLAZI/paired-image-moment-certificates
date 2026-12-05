"""Check every article table against the archived per-query or per-trial records."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
if not (root/'jws_measure').exists():root=root.parent
ext=root/'external' if (root/'external').exists() else root/'jws_submission'/'external'
audit=root/'jws_audit' if (root/'jws_audit').exists() else root/'jws_maturity_audit'
meas=root/'jws_measure'/'results';lumi=root/'jws_lumi'/'results';ext=ext/'results'

def concat(paths):
    return pd.concat([pd.read_csv(x) for x in sorted(paths) if x.stat().st_size>5],ignore_index=True)

def assert_array(numbers,expected):
    assert np.allclose(numbers,expected,rtol=0,atol=1e-8),(numbers,expected)

scenes=['Igneous','Drexel','Meta','COIL'];aa=pd.read_csv(audit/'results'/'summary.csv').set_index('scene')
for s,n,correct,zero,opp,lower,mean in zip(scenes,(162,120,108,1100),(114,75,84,668),(70,27,48,633),(92,93,60,467),(70,27,47,625),(15.90,11.77,12.52,12.83)):
    t=pd.read_csv(meas/(s+'_first.csv'));m=pd.read_csv(meas/(s+'_verified.csv'))
    assert_array((len(t),(t.full==t.object).sum(),(t.status==1).sum(),(t.status==2).sum(),aa.loc[s,'affine_subdivision_or_lp_stops']),(n,correct,zero,opp,lower))
    assert len(m)==n and (m.lower==m.upper).all() and abs(m.upper.mean()-mean)<.005
all_first=concat([meas/(s+'_first.csv') for s in scenes]);assert_array(((all_first.full!=all_first.neutral).sum(),(all_first.neutral==all_first.object).sum(),(all_first.full==all_first.object).sum()),(66,938,941))

dfs=[concat((lumi/'continuous').glob('*_trials.csv')),concat((lumi/'covariance').glob('*_trials.csv'))];dr=pd.concat(dfs,ignore_index=True);dr=dr[dr.object!='Bark'];kt=concat(ext.glob('*_trials.csv'))
for coll,dat,desired in [('Drexel',dr,{'projected':(1159,18,18,17,8,11,7),'gradient':(1406,18,12,0,0,0,0),'covariance':(1403,18,12,0,0,0,0)}),('KTH',kt,{'projected':(568,9,9,9,4,5,8),'gradient':(714,9,5,0,0,0,0),'covariance':(718,9,6,0,0,0,0)})]:
    for key,expected in desired.items():
        t=dat[dat.method==key];s=t[t.smooth_primary==1]
        results=(len(t),t[t.smooth_switch==1].object.nunique(),t[t.smooth_swap==1].object.nunique(),s.object.nunique(),s[s.smooth_stable==1].object.nunique(),s[s['mode']=='fixed'].object.nunique(),s[(s.object==s.smooth_a)|(s.object==s.smooth_b)].object.nunique());assert_array(results,expected)
for sample,expected in [(dr,{'covariance':2.15,'gradient':4.56}),(kt,{'covariance':23.60,'gradient':47.43})]:
    for direction,minimum in expected.items():
        switches=sample[(sample.method==direction)&(sample.smooth_switch==1)]
        distances=switches[['smooth_dh','smooth_dv']].divide([2e-5,2e-3]).max(axis=1)
        assert len(distances)>0 and (distances>1).all() and round(distances.min(),2)==minimum
for paths,n,sw,mind in [((lumi/'natural').glob('*_endpoints.csv'),6039,2694,.01123),(ext.glob('*_pairs.csv'),2376,1057,.01570)]:
    t=concat(paths);assert_array((len(t),t.class_switch.sum(),t.exact.sum(),t.primary.sum()),(n,sw,0,0));assert abs(t.dh.min()-mind)<.000005 and t.dh.min()>2e-5
op=pd.read_csv(lumi/'optical_summary.csv').set_index('condition');assert_array(op.loc[['two_lamps','gain_8','gain_16'],['attempts','crossings','exact','primary']],[(864,864,0,1),(144,104,0,0),(144,105,0,1)])
u=concat((lumi/'use').glob('*.csv'));t=u[u.duplicate_reference_query==0];assert_array((len(u),len(t),t.correct.sum(),(t.witness==0).sum()),(1227,1113,596,251));assert_array(t.groupby('object')[['witness','gradient']].mean().mean(),(13.244521876586127,12.947273566155982))
k=concat(ext.glob('*_observed.csv'));assert_array((len(k),k.correct.sum(),(k.witness==0).sum()),(1584,965,196));assert_array((k.witness.mean(),k.gradient.mean()),(29.474747474747474,30.18371212121212))
for a,b,val,lo,hi in [('direct','witness',2.50,2.06,2.93),('all','witness',2.52,1.91,3.12),('direct','gradient',2.88,2.33,3.40),('gradient','witness',-.25,-.61,.12),('affine_tight','cone',-.13,-.60,.33)]:
    tt=pd.read_csv(lumi/'camera_clock_summary.csv').set_index(['base','method']).loc[(a,b)];assert_array(np.round(tt[['saved_ms','lower_ms','upper_ms']].to_numpy(dtype=float),2),(val,lo,hi))
r=pd.read_csv(lumi/'replay.csv');assert len(r)==76 and r.smooth_switch.sum()==0
row=pd.read_csv(lumi/'continuous'/'Cloth3_projected.csv').iloc[0];assert row.smooth_a=='Cloth3' and row.smooth_b=='Carpet2';assert_array(np.round([row.smooth_ma*1e4,row.smooth_mb*1e4,row.smooth_la*1e4,row.smooth_lb*1e4],3),[1.682,1.545,1.473,1.337]);assert abs(row.rms255-.146)<.0005
sens=pd.read_csv(ext/'retained_sensitivity.csv').groupby(['collection','scale']).certified.sum();assert_array(list(sens.loc['Drexel']),[2,8,17,17,0]);assert_array(list(sens.loc['KTH']),[0,4,9,8,1])

# Table 2 uses the same positive pair and target under each of five encodings.
enc = pd.read_csv(root / 'verification' / 'results' / 'precision_by_pair.csv')
key = ['panel', 'specimen']
original = enc[enc.encoding == 'original'].set_index(key).sort_index()
assert len(original) == 26 and int(original.certified.sum()) == 26
expected = {
    'original': (26, 17, 9),
    'rgb8': (8, 0, 0),
    'rgb16': (26, 0, 0),
    'symmetric8': (1, 0, 0),
    'symmetric16': (25, 4, 6),
}
assert len(enc) == 130 and set(enc.encoding) == set(expected)
for mode, counts in expected.items():
    group = enc[enc.encoding == mode].set_index(key).sort_index()
    assert group.index.is_unique and group.index.equals(original.index)
    assert group.target.equals(original.target)
    assert (group['switch'] == (group.winner_a != group.winner_b)).all()
    same = (group.winner_a == original.winner_a) & (group.winner_b == original.winner_b)
    assert (group.same_labels_as_original == same).all()
    certified = group.certified.groupby(level='panel').sum()
    assert (group['switch'].sum(), certified['Drexel'], certified['KTH']) == counts
    assert ((group.common_h_pass & group.common_colour_pass) == group.common).all()
    assert (group.certified <= (group.common & group['switch'])).all()
channel16 = enc[enc.encoding == 'rgb16']
assert channel16.same_labels_as_original.eq(1).all()
assert (channel16.separation_h_lower > 2e-5).all()
assert (channel16.separation_colour_upper <= 2e-3).all()
print('All four tables, the RGB encoding checks, both gradient controls, illumination comparisons, sensitivity, timing contrasts and main text counts passed.')
