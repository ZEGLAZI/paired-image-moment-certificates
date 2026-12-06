"""Prepare public, integrity-checked inputs for a full S5 replay."""
import argparse
import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

RES="https://raw.githubusercontent.com/akamaster/pytorch_resnet_cifar10/master/pretrained_models/"
V6="https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/"
FILES={
    "resnet20.th":(RES+"resnet20-12fca82f.th","12fca82f0bebc4135bf1f32f6e3710e61d5108578464b84fd6d7f5c1b04036c8"),
    "resnet56.th":(RES+"resnet56-4bfd9763.th","4bfd97631478d6b638d2764fd2baff3edb1d7d82252d54439343b6596b9b5367"),
    "cifar10.1_v6_data.npy":(V6+"cifar10.1_v6_data.npy","2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6"),
    "cifar10.1_v6_labels.npy":(V6+"cifar10.1_v6_labels.npy","ae40beda001693674edc94d925ee8268cfe68905f8f9aff800c8dcdfcd6c9448"),
}
TEST="40351d587109b95175f43aff81a1287e"


def digest(path,method):
    with path.open("rb") as f: return hashlib.file_digest(f,method).hexdigest()


def fetch(path,url,method,expected):
    if path.exists() and digest(path,method)==expected:return
    temp=path.with_suffix(path.suffix+".part")
    with urllib.request.urlopen(url,timeout=120) as conn, temp.open("wb") as target:
        shutil.copyfileobj(conn,target)
    if digest(temp,method)!=expected: raise ValueError(f"{path.name}: integrity check failed")
    temp.replace(path)


def main(folder,archive):
    folder.mkdir(exist_ok=True,parents=True)
    for name,(url,sha) in FILES.items():fetch(folder/name,url,"sha256",sha)
    target=folder/"test_batch"
    if target.exists() and digest(target,"md5")==TEST:return
    if archive is None:
        archive=folder/"cifar-10-python.tar.gz"
        fetch(archive,"https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz","md5","c58f30108f718f92721af3b95e74349a")
    with tarfile.open(archive,"r:gz") as f:
        data=f.extractfile("cifar-10-batches-py/test_batch").read()
    if hashlib.md5(data).hexdigest()!=TEST:raise ValueError("official test batch differs")
    tmp=folder/"test_batch.part"
    tmp.write_bytes(data);tmp.replace(target)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("--cifar-archive",type=Path)
    opts=p.parse_args();main(opts.folder,opts.cifar_archive)
