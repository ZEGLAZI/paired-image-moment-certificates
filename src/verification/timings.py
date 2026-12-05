"""Reconstruct paired image and material contrasts from the archived individual timings."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

PAIRS=[('affine_tight','cone'),('gradient','witness'),('direct','witness'),
       ('all','witness'),('direct','gradient'),('all','gradient')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out',type=Path,default=Path('reproduced'))
    args=parser.parse_args()
    folder=args.root/'jws_lumi/results'
    raw=pd.read_csv(folder/'camera_clock.csv.gz')
    if len(raw)!=2850 or not np.isfinite(raw.ms).all() or (raw.ms<=0).any():
        raise ValueError("invalid or missing individual readings")
    table=raw.pivot(index=['object','key','rep'],columns='method',values='ms').sort_index()
    if table.shape!=(475,6) or table.isna().any().any():
        raise ValueError("incomplete paired repetitions")
    rng=np.random.default_rng(41125)
    draws=rng.integers(0,19,size=(10000,19))
    output=[]
    image_output=[]
    for base,method in PAIRS:
        differences=[]
        for (material,image),group in table.groupby(level=['object','key'],sort=True):
            reps=set(group.index.get_level_values('rep'))
            if reps!=set(range(5)):
                raise ValueError("image with missing repeats")
            delta=float(np.median(group[base].to_numpy()-group[method].to_numpy()))
            differences.append((material,delta))
            image_output.append(dict(base=base,method=method,material=material,image=image,paired_median_ms=delta))
        dif=pd.DataFrame(differences,columns=['material','time']).groupby('material',sort=True).time
        if not (dif.size()==5).all() or len(dif)!=19:
            raise ValueError("unbalanced material panel")
        material=dif.mean().to_numpy()
        intervals=np.quantile(material[draws].mean(axis=1),[.025,.975])
        output.append(dict(base=base,method=method,saved_ms=material.mean(),lower_ms=intervals[0],upper_ms=intervals[1]))
    result=pd.DataFrame(output)
    old=pd.read_csv(folder/'camera_clock_summary.csv').set_index(['base','method'])
    cols=['saved_ms','lower_ms','upper_ms']
    delta=(result.set_index(['base','method'])[cols]-old[cols]).abs()
    if len(delta)!=6 or delta.isna().any().any() or delta.max().max()>1e-10:
        raise ArithmeticError("reconstructed contrasts disagree with archived summary")
    args.out.mkdir(exist_ok=True,parents=True)
    result.to_csv(args.out/'timing_contrasts.csv',index=False)
    pd.DataFrame(image_output).to_csv(args.out/'timing_images.csv',index=False)
    print(result.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
