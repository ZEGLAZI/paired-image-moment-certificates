"""Download small NORB, verify the standard digests, and retain left/right image order."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError
import argparse, gzip, hashlib, shutil, time

URL = "https://cs.nyu.edu/~yann/data/norb-v1.0-small/"
PARTS = {
    "train": "smallnorb-5x46789x9x18x6x2x96x96-training-",
    "test": "smallnorb-5x01235x9x18x6x2x96x96-testing-",
}

SHA256 = {
    "smallnorb-5x46789x9x18x6x2x96x96-training-cat.mat.gz": "2784e542c1922060691090952b6cd6278879a216c90f81476f0f00256d42cdaa",
    "smallnorb-5x01235x9x18x6x2x96x96-testing-cat.mat.gz": "ecaf6d5bb8c3bc5eab9cf0258f6d2198dd474e016e374836fc097f2e5ff509ff",
    "smallnorb-5x01235x9x18x6x2x96x96-testing-info.mat.gz": "16adf314226327ee006d1a44db8cfef52773c06c829951d5653a9f6f310248a2",
    "smallnorb-5x46789x9x18x6x2x96x96-training-info.mat.gz": "de7eb932ebe7a4ee16217fead60660d0eb3d23632c2f4d1c51f88c501c17bf32",
    "smallnorb-5x46789x9x18x6x2x96x96-training-dat.mat.gz": "5ffd6272a07d32695ee1082a26a41a93a37aab8c28da047f8c34ed348d214873",
    "smallnorb-5x01235x9x18x6x2x96x96-testing-dat.mat.gz": "cf7104eed3e51174d2f65b66d1e5878b9da233b886f161b0d88f4510ba2c7474",
}


def chunkget(url, out):
    def request(url, headers={}):
        return urlopen(
            Request(url, headers={"User-Agent": "JWS-reproduction/1.0", **headers}), timeout=45
        )

    for n in range(3):
        try:
            with request(url + "?jws_scope=full" + str(n)) as r, out.open("wb") as f:
                shutil.copyfileobj(r, f)
            with gzip.open(out, "rb") as f:
                while f.read(4 << 20):
                    pass
            return
        except (URLError, OSError, EOFError) as e:
            print("Retrying", out.name, type(e).__name__, flush=True)
            time.sleep(n + 1)
    with request(url + "?jws_scope=size", {"Range": "bytes=0-0"}) as r:
        size = int(r.headers["Content-Range"].split("/")[-1])
        r.read()
    with out.open("wb") as f:
        for start in range(0, size, 6 << 20):
            end = min(size, start + (6 << 20)) - 1
            for retry in range(6):
                try:
                    with request(
                        url + f"?jws_scope={start}_{retry}", {"Range": f"bytes={start}-{end}"}
                    ) as r:
                        b = r.read()
                        assert r.headers["Content-Range"].startswith(f"bytes {start}-{end}/")
                    assert len(b) == end - start + 1
                    f.write(b)
                    break
                except (URLError, OSError, AssertionError) as e:
                    if retry == 5:
                        raise
                    time.sleep(retry + 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True, parents=True)

    def get(job):
        split, stem, kind = job
        n = stem + kind + ".mat.gz"
        target = a.folder / n
        if not target.is_file():
            temp = target.with_suffix(".part")
            chunkget(URL + n, temp)
            temp.replace(target)
        dec = a.folder / (split + "_" + kind + ".mat")
        h = hashlib.sha256()
        md = hashlib.md5()
        with target.open("rb") as f:
            while b := f.read(4 << 20):
                h.update(b)
                md.update(b)
        if h.hexdigest() != SHA256[n]:
            raise ValueError("Wrong archive content: " + n)
        with gzip.open(target, "rb") as f, dec.open("wb") as w:
            shutil.copyfileobj(f, w)
        print(n, h.hexdigest(), md.hexdigest(), dec.stat().st_size, flush=True)

    with ThreadPoolExecutor(6) as pool:
        list(
            pool.map(
                get,
                [
                    (split, stem, kind)
                    for split, stem in PARTS.items()
                    for kind in ["cat", "dat", "info"]
                ],
            )
        )


if __name__ == "__main__":
    main()
