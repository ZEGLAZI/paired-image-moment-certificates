"""Audit the true-class experiment, its path selection, all proposals and retained PNGs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from transfer import configure,features,make_gallery,METHODS,AMPLITUDES,TARGETS
from verify import exact_rows,pvalue


def verify_path(folder,model,cl):
    import cv2
    table=pd.read_csv(folder/"candidates.csv",float_precision="round_trip")
    dirs=pd.read_csv(folder/"directions.csv")
    assert len(dirs)==len(METHODS)*len(TARGETS)
    assert len(table)==(dirs.available*dirs.centres).sum()*len(AMPLITUDES)
    assert np.array_equal(table.trial,np.arange(len(table)))
    with np.load(folder/"features.npz") as f:
        exact=exact_rows(model.p,model.labels,f,table.target.to_numpy())
        saved=table[["winner_a","winner_b","common","certified"]].itertuples(index=False,name=None)
        for row,claim in zip(exact,saved,strict=True):
            assert row==claim,(folder,row,claim)
        count=0
        for meta in folder.glob("*_selected.csv"):
            stem=meta.name.removesuffix("_selected.csv")
            idx=int(pd.read_csv(meta).iloc[0].trial)
            assert table.iloc[idx].certified==1
            if stem.endswith("_correct"):
                assert table.iloc[idx].true_on_one_side
            codes=[]
            for side in "ab":
                im=cv2.imread(str(folder/(stem+"_"+side+".png")),cv2.IMREAD_UNCHANGED)
                assert im.dtype==np.uint16
                rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
                codes.append(rgb.astype(np.int32))
                frame=cl.run(rgb)
                assert np.array_equal(features(frame),f['x'+side][idx]) and np.array_equal(frame.h,f['h'+side][idx])
            assert np.array_equal(codes[0][:,:,2],codes[1][:,:,2])
            assert np.array_equal(codes[0][:,:,:2].sum(axis=2),codes[1][:,:,:2].sum(axis=2))
            count+=1
    return table,count


def path_requirement(model,spec,rival):
    i,j=[np.flatnonzero(model.labels==x).item() for x in (spec,rival)]
    diff=model.p[i]-model.p[j]
    required=[]
    for k in TARGETS:
        mask=np.arange(len(diff))!=63+k
        den=abs(diff[63+k])
        required.append((.002*np.sqrt(np.sum(diff[mask]**2))+1e-8)/den if den else np.inf)
    return np.min(required)


def run(root,output):
    cl,model=make_gallery(root,"KTH")
    per=[];data=[];policies=[];n_rows=0;n_png=0;n_paths=0
    for folder in sorted((output/"correct_paths").iterdir()):
        spec=folder.name
        cat=spec.rsplit("-sample_",1)[0]
        rec=pd.read_csv(folder/"recorded.csv")
        assert len(rec)==36 and set(rec.specimen)=={spec}
        data.append(rec)
        policies_spec=pd.read_csv(folder/"policies.csv",float_precision="round_trip")
        policies.append(policies_spec)
        elig=pd.read_csv(folder/"eligible.csv",float_precision="round_trip")
        filtered={}
        for row in elig.itertuples():
            r=path_requirement(model,spec,row.endpoint_rival)
            assert np.isclose(r,row.requirement,rtol=1e-12,atol=0.)
        idx_r=None if elig.empty else int(elig.loc[elig.requirement.idxmin()].eligible_id)
        for line in policies_spec.itertuples():
            assert int(line.path_found)==int(bool(len(elig))) and line.eligible_count==len(elig)
            outcomes={}
            if line.path_found:
                idx=int(line.eligible_id)
                assert idx==(0 if line.policy=="first" else idx_r)
                assert line.left_label==spec and line.right_label!=spec
                e=elig.loc[elig.eligible_id==idx].iloc[0]
                assert (e.scale,e.pose,e.light_a,e.light_b)==(line.scale,line.pose,line.light_a,line.light_b)
                if idx not in filtered:
                    table,ng=verify_path(folder/f"path_{idx:03}",model,cl)
                    filtered[idx]=table;n_png+=ng;n_rows+=len(table);n_paths+=1
                table=filtered[idx]
                true=(table.winner_a==spec)|(table.winner_b==spec)
                assert np.array_equal(true.astype(int),table.true_on_one_side)
                for method,g in table.groupby("method"):
                    outcomes[method]=(len(g),int(g.switch.any()),int((g.switch*g.common).any()),
                                      int(g.certified.any()),int((g.certified*g.true_on_one_side).any()))
            for method in METHODS:
                vals=outcomes.get(method,(0,0,0,0,0))
                per.append(dict(specimen=spec,category=cat,policy=line.policy,method=method,
                                candidates=vals[0],any_switch=vals[1],any_common_switch=vals[2],
                                any_certificate=vals[3],correct_certificate=vals[4]))
    per=pd.DataFrame(per)
    assert len(per)==22*2*3 and per.category.nunique()==11
    out=output/"summary_correct";out.mkdir(exist_ok=True)
    total=per.groupby(["policy","method"])[["candidates","any_switch","any_common_switch","any_certificate","correct_certificate"]].sum()
    total.to_csv(out/"by_method.csv");per.to_csv(out/"by_specimen.csv",index=False)
    pp=pd.concat(policies,ignore_index=True);pp.to_csv(out/"policies.csv",index=False)
    pics=pd.concat(data,ignore_index=True);pics.to_csv(out/"recorded.csv",index=False)
    assert len(pics)==792 and len(pics[["specimen","scale","pose","light"]].drop_duplicates())==792
    cats=per.groupby(["policy","method","category"]).correct_certificate.sum().unstack("method")
    cats.to_csv(out/"categories.csv")
    primary=cats.loc["ranked"]
    tests=[]
    for method in ("gradient","covariance"):
        d=primary.projected-primary[method]
        wins,losses=int((d>0).sum()),int((d<0).sum())
        tests.append(dict(control=method,higher_categories=wins,lower_categories=losses,
                          tied_categories=int((d==0).sum()),p_one_sided=pvalue(wins,losses)))
    tests.sort(key=lambda t:t["p_one_sided"])
    prev=0
    for i,test in enumerate(tests):
        prev=max(prev,min(1,(2-i)*test["p_one_sided"]))
        test["holm_p"]=prev
    pd.DataFrame(tests).to_csv(out/"paired.csv",index=False)
    paths=pp.loc[pp.policy=="ranked"]
    use=pp.pivot(index="specimen",columns="policy",values="eligible_id").dropna()
    diff=per.loc[per.method=="projected"].pivot(index="specimen",columns="policy",values="correct_certificate")
    info=dict(unique_paths=n_paths,unique_candidates=n_rows,verified_saved_pairs=n_png,
              photos=len(pics),correct_photos=int(pics.correct.sum()),specimens_with_path=int(paths.path_found.sum()),
              different_paths=int((use['first']!=use.ranked).sum()),ranked_only=int((diff.ranked>diff['first']).sum()),
              first_only=int((diff['first']>diff.ranked).sum()),winning_categories=int((primary.projected>0).sum()))
    pd.DataFrame([info]).to_csv(out/"audit.csv",index=False)
    print(total.to_string(),flush=True)
    print(pd.DataFrame(tests).to_string(index=False),flush=True)
    print(info,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    run(configure(args.evidence),args.out)
