"""Summarize interval-checked pair and specimen outcomes with a locked geometry split."""
from pathlib import Path
import argparse
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);a=p.parse_args();d=a.study
    counts=pd.concat([pd.read_csv(x) for x in sorted((d/'audit').glob('*_counts.csv'))],ignore_index=True)
    results=pd.concat([pd.read_csv(x,dtype={'geometry':str}) for x in sorted((d/'certified').glob('*.csv.gz'))],ignore_index=True)
    keys=['panel','model','specimen','a','b','target'];assert not results.duplicated(keys).any() and len(results)==9*counts.correct_error.sum()
    assert (results.box_worst<0).all() and not (results.segment=='open').any()
    path=d/'summary';path.mkdir(exist_ok=True);positive=results[results.segment=='yes'];positive.to_csv(path/'positive_targets.csv',index=False)
    summary=[];locked=[]
    for (panel,name),group in counts.groupby(['panel','model']):
        sub=results[(results.model==name)&(results.panel==panel)];pos=sub[sub.segment=='yes'];discovery=[15,30,45] if panel=='Drexel' else [7]
        for spec in sorted(group.specimen):
            v=pos[pos.specimen==spec];ds=v[v.primary_axis.isin(discovery)];ts=v[~v.primary_axis.isin(discovery)];selected=None;test=pd.DataFrame();repeat=False
            if len(ds):
                ranked=ds.groupby('target').geometry.nunique();selected=int(min(ranked[ranked==ranked.max()].index));test=ts[ts.target==selected];repeat=bool(set(ds.loc[ds.target==selected,'rival_id'])&set(test.rival_id))
            locked.append(dict(panel=panel,model=name,specimen=spec,chosen_target=selected,discovery=len(ds)>0,test=bool(len(test)),same_rival=repeat))
        locks=pd.DataFrame(locked);ls=locks[(locks.model==name)&(locks.panel==panel)]
        summary.append(dict(panel=panel,model=name,specimens=len(group),**group[['photos','correct','pairs','switches','correct_error','fixed_h']].sum().to_dict(),tested=len(sub),crossed=sum(sub.box!='corner_no'),positive_targets=len(pos),positive_pairs=len(pos[['specimen','a','b']].drop_duplicates()),positive_geometries=len(pos[['specimen','geometry']].drop_duplicates()),positive_specimens=pos.specimen.nunique(),locked_discovery=ls.discovery.sum(),locked_test=ls.test.sum(),locked_rival=ls.same_rival.sum()))
    pd.DataFrame(locked).to_csv(path/'locked_geometry.csv',index=False);final=pd.DataFrame(summary);final.to_csv(path/'panel_results.csv',index=False);print(final.to_string(index=False));print(positive[['panel','model','specimen','geometry','a','b','target','rival_id','leaves','segment_bound']].to_string(index=False));print(pd.DataFrame(locked).query('discovery or test').to_string(index=False))

if __name__=='__main__':main()
