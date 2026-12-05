"""Select public calibrated, fixed-pose illuminations, without consulting any classifier score."""
from pathlib import Path,PurePosixPath
from hashlib import sha256
import argparse, tarfile
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent

def run(archive,out):
    out.mkdir(exist_ok=True,parents=True);registry=[];sel={};targets=[('main',45,0),('top',0,0)]+[(f'r{e}_{a}',e,a) for e in (45,70) for a in range(0,360,45)]
    with tarfile.open(archive,'r|gz') as f:
        for mem in f:
            path=PurePosixPath(mem.name);parts=path.parts
            if path.name.lower() not in ('lights.txt','light.txt') or len(parts)<4:continue
            obj,pose=parts[-3:-1];
            if pose not in [f'D2_IN{a:02}_OUT00' for a in (15,30,45,60,75,90)]:continue
            entries=[]
            for line in f.extractfile(mem).read().decode().splitlines():
                x=line.split()
                if len(x)!=7:continue
                xyz=np.array(x[1:4],float);w=np.array(x[4:],float)
                if not np.all(w>0) or not np.linalg.norm(xyz):continue
                entries.append((x[0],xyz/np.linalg.norm(xyz),w))
            seen=set()
            for target,e,a in targets:
                er,ar=np.deg2rad([e,a]);vec=np.array([np.sin(er)*np.cos(ar),np.sin(er)*np.sin(ar),np.cos(er)])
                code,norm,w=min(entries,key=lambda q:(-q[1]@vec,q[0]));original=str(path.parent/(code+'.exr'))
                if original in seen:continue
                seen.add(original); dest=f'{obj}_{pose}_{code}.exr'; row=dict(object=obj,angle=int(pose[5:7]),source=original,target=target,member=dest,**dict(zip(('x','y','z'),norm)),**dict(zip(('wr','wg','wb'),w)));registry.append(row);sel[original.lower()]=row
    with tarfile.open(archive,'r|gz') as f:
        for mem in f:
            if mem.name.lower() not in sel:continue
            row=sel[mem.name.lower()];b=f.extractfile(mem).read();dest=out/row['member'];dest.write_bytes(b);row['sha256']=sha256(b).hexdigest();row['source']=mem.name
    tab=pd.DataFrame(registry);assert len(tab)==len(sel) and tab.sha256.notna().all();assert (tab.target=='main').sum()==120;tab.to_csv(out.parent/'exposures.csv',index=False);print(len(tab),tab.object.nunique(),len(tab[['object','angle']].drop_duplicates()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,default=ROOT/'work/sources');a=p.parse_args();run(a.archive,a.out)
