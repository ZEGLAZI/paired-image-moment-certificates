"""Fetch the original CIFAR-10 binary tarball and the official ResNet-18 weights."""

import argparse, hashlib, shutil
from pathlib import Path
from urllib.request import Request, urlopen

FILES = [
    (
        "cifar-10-binary.tar.gz",
        "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz",
        "md5",
        "c32a1d4ab5d03f1284b67883e8d87530",
    ),
    (
        "resnet18-f37072fd.pth",
        "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "sha256",
        "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    ),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    for name, url, hashfn, digest in FILES:
        target = args.folder / name
        if not target.is_file():
            tmp = target.with_suffix(".partial")
            with urlopen(
                Request(url, headers={"User-Agent": "JWS-reproduction/1.0"}), timeout=120
            ) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f)
            with tmp.open("rb") as f:
                assert hashlib.file_digest(f, hashfn).hexdigest() == digest
            tmp.replace(target)
        with target.open("rb") as f:
            assert hashlib.file_digest(f, hashfn).hexdigest() == digest
        print(name, digest, flush=True)


if __name__ == "__main__":
    main()
