"""Download the pinned SIDD-CC noisy images listed in the protocol, with source checksums."""
import argparse, concurrent.futures, hashlib, json, os, time
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.parse import quote
import pandas as pd
REPO='MhdMohammadi/SIDD-CC'
def get(url):
    with urlopen(Request(url,headers={'User-Agent':'JWS-reproducible-vision-study/1.0'}),timeout=45) as r:
        return r.read()
def retry(f,*args):
    for attempt in range(4):
        try:return f(*args)
        except Exception:
            if attempt==3:raise
            time.sleep(2**attempt)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--revision');a=p.parse_args()
    a.folder.mkdir(exist_ok=True,parents=True)
    revision=a.revision or json.loads(retry(get,'https://huggingface.co/api/datasets/'+REPO))['sha']
    api=f'https://huggingface.co/api/datasets/{REPO}/tree/{revision}/SRGB/train/Data'
    base=f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/'
    entries=retry(get,base+'SRGB/train/Scene_Instances.txt').decode().splitlines()
    s=sorted(x.strip() for x in entries if x.startswith(tuple(f'{n:04}_001_S6_00100_' for n in (1,2,3,4,5,6,8))))
    assert len(s)==7
    rows=[]
    for group in s:
        files=sorted([f for f in json.loads(retry(get,api+'/'+group)) if '_NOISY_SRGB_' in f['path']],key=lambda f:f['path'])
        assert len(files)==2
        for order,ent in enumerate(files):
            rows.append(dict(group=group,instance=int(group.split('_')[0]),ordinal=order+1,name=Path(ent['path']).name,
                             path=ent['path'],size=ent['size'],sha256=ent['lfs']['oid'],revision=revision))
    def one(row):
        out=a.folder/row['name']
        if not out.is_file() or hashlib.sha256(out.read_bytes()).hexdigest()!=row['sha256']:
            content=get(base+row['path']+'?download=true')
            if len(content)!=row['size'] or hashlib.sha256(content).hexdigest()!=row['sha256']:
                raise ValueError(f"Incomplete or incorrect public source: {row['name']}, received {len(content)} bytes.")
            tmp=out.with_suffix('.part');tmp.write_bytes(content);tmp.replace(out)
        return row['name']
    pd.DataFrame(rows).to_csv(a.folder/'manifest.csv',index=False)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for name in pool.map(lambda row:retry(one,row),rows):print(name,'verified',flush=True)
    print(revision,sum(r['size'] for r in rows),flush=True)
if __name__=='__main__':main()
