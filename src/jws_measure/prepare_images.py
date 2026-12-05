"""Rebuild each evaluation PNG from the public photographic archive and verify both SHA-256 hashes."""
from pathlib import Path,PurePosixPath
from hashlib import sha256
from zipfile import ZipFile
import argparse,ctypes as ct,ctypes.util,io,os,tarfile,tempfile
import numpy as np,pandas as pd
from PIL import Image
from dataset import ROOT,R

def rock_bytes(source,wanted):
    wanted=set(wanted)
    if source.is_dir():
        for p in source.rglob('*'):
            if p.name in wanted:
                yield p.name,p.read_bytes();wanted.remove(p.name)
                if not wanted:break
        return
    lib=ct.CDLL(ctypes.util.find_library('archive'));ptr=ct.c_void_p
    def fn(name,result,*args):
        f=getattr(lib,name);f.restype=result;f.argtypes=list(args);return f
    ar=fn('archive_read_new',ptr)();fn('archive_read_support_filter_all',ct.c_int,ptr)(ar);fn('archive_read_support_format_all',ct.c_int,ptr)(ar)
    if fn('archive_read_open_filename',ct.c_int,ptr,ct.c_char_p,ct.c_size_t)(ar,os.fsencode(source),1<<20)<0:raise ValueError('Cannot open RAR')
    nxt=fn('archive_read_next_header',ct.c_int,ptr,ct.POINTER(ptr));name=fn('archive_entry_pathname_utf8',ct.c_char_p,ptr);size=fn('archive_entry_size',ct.c_longlong,ptr);read=fn('archive_read_data',ct.c_ssize_t,ptr,ptr,ct.c_size_t)
    try:
        while wanted:
            e=ptr();status=nxt(ar,ct.byref(e))
            if status==1:break
            if status<0:raise ValueError('Incomplete RAR before all listed images were found')
            leaf=PurePosixPath(name(e).decode('utf8').replace(chr(92),'/')).name
            if leaf not in wanted:continue
            n=size(e);output=ct.create_string_buffer(n);assert read(ar,output,n)==n
            wanted.remove(leaf);yield leaf,output.raw
    finally:fn('archive_read_free',ct.c_int,ptr)(ar)

def drexel_bytes(source,records):
    import OpenEXR
    wanted={r.source:r for r in records};dirs={str(PurePosixPath(m).parent):m for m in wanted};cal={}
    with tarfile.open(source,'r|gz') as z:
        for m in z:
            p=PurePosixPath(m.name);parent=str(p.parent)
            if parent not in dirs or p.name.lower() not in ('lights.txt','light.txt'):continue
            entries=[]
            for line in z.extractfile(m).read().decode().splitlines():
                parts=line.split()
                if len(parts)!=7:continue
                xyz,white=np.split(np.array(parts[1:],dtype=float),2)
                if np.any(white<=0) or not np.linalg.norm(xyz):continue
                entries.append((-np.dot(xyz/np.linalg.norm(xyz),[2**-.5,0,2**-.5]),parts[0],white))
            _,stem,white=min(entries,key=lambda r:(r[0],r[1]));assert stem.lower()==PurePosixPath(dirs[parent]).stem.lower();cal[dirs[parent]]=white
    assert set(cal)==set(wanted)
    with tarfile.open(source,'r|gz') as z,tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'exposure.exr'
        for m in z:
            if m.name not in wanted:continue
            raw=z.extractfile(m).read();path.write_bytes(raw)
            with OpenEXR.File(str(path),separate_channels=True) as f:a=np.stack([f.channels()[c].pixels for c in 'RGB'],axis=2).astype(float)
            v=a/cal[m.name];v=np.clip(v/np.percentile(v,99),0,1);srgb=np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055)
            yield wanted[m.name],raw,Image.fromarray(np.rint(srgb*255).astype('uint8')).resize((224,224),Image.Resampling.BICUBIC)

def inputs(scene,source,records):
    if scene=='Drexel':yield from drexel_bytes(source,records);return
    if scene=='COIL':
        with ZipFile(source) as z:
            for row in records:
                raw=z.read(row.source)
                with Image.open(io.BytesIO(raw)) as im:yield row,raw,im.convert('RGB').resize((224,224),Image.Resampling.BICUBIC)
        return
    wanted={PurePosixPath(r.source).name:r for r in records};assert len(wanted)==len(records)
    for key,raw in rock_bytes(source,wanted):
        row=wanted[key];size=896 if scene=='SedWide' else 448;out=size//2
        with Image.open(io.BytesIO(raw)) as im:
            im=im.convert('RGB');w,h=im.size;x=(w-size)//2;y=(h-size)//2
            yield row,raw,im.crop((x,y,x+size,y+size)).resize((out,out),Image.Resampling.BICUBIC)

def run(scene,source,check_only):
    records=list(pd.read_csv(R/f'{scene}_manifest.csv').itertuples());done=set()
    for r,raw,image in inputs(scene,source,records):
        assert sha256(raw).hexdigest()==r.source_sha256 and sha256(np.asarray(image).tobytes()).hexdigest()==r.pixels_sha256,r.name
        if not check_only:
            path=ROOT/r.file;path.parent.mkdir(parents=True,exist_ok=True);image.save(path,compress_level=2)
        done.add(r.name)
    assert done=={r.name for r in records};print(scene,len(done),'original files and RGB hashes verified',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('scene',choices=['SedTight','SedWide','Igneous','Meta','Drexel','COIL']);ap.add_argument('source',type=Path);ap.add_argument('--check-only',action='store_true');args=ap.parse_args();run(args.scene,args.source,args.check_only)
