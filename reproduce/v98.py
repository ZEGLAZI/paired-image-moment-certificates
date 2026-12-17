"""Verify the V9.8 experiments on Python 3.12. See V98.md for the study map."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "data/pr/v98.json").read_text())
ARCHIVES = ("native completion400 vit_audit continuation comparison forest recent "
            "deletion legacy_s4 legacy_s5 legacy_s7").split()
PREVIOUS = {str(i): str(i) for i in range(1, 7)}
PREVIOUS.update({f"S{i}": f"S{i if i < 7 else (15 if i == 7 else i + 9)}"
                 for i in range(1, 15)})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source(bundle):
    if bundle:
        data = bundle.read_bytes()
    else:
        parts = []
        for record in META["parts"]:
            part = ROOT / record["path"]
            data = part.read_bytes()
            require(len(data) == record["bytes"] and digest(data) == record["sha256"],
                    f"Corrupt part: {part}")
            parts.append(data)
        data = b"".join(parts)
    require(len(data) == META["bytes"] and digest(data) == META["sha256"],
            "Unexpected bundle digest")
    return zipfile.ZipFile(io.BytesIO(data))


def run(folder, script, *args, output=None, capture=False):
    env = os.environ.copy()
    for name in ("PR_OUT", "PR_TRAIN", "BASE96", "PYTHONOPTIMIZE", "PYTHONPATH"):
        env.pop(name, None)
    if output:
        env.update(PR_OUT=str(output), PR_DATA=str(output))
    for name in ("OMP", "OPENBLAS", "MKL", "NUMBA", "NUMEXPR"):
        env[name + "_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    res = subprocess.run([sys.executable, "-B", script, *args], cwd=folder, env=env,
                         text=True, stdout=subprocess.PIPE if capture else None, check=True)
    return res.stdout


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(expected, actual):
    require(expected.read_bytes() == actual.read_bytes(), f"Mismatch: {actual}")


def example(folder):
    got = run(folder, "select_inputs.py", "example.csv", "--optional", "TL,TR,BL,BR",
              "--target", "95", capture=True)
    require(got.splitlines() == (folder / "example_results.csv").read_text().splitlines(),
            "Subset example failed")
    rows = list(csv.DictReader(io.StringIO(got)))
    keep = [r for r in rows if r["compatible"] == "1"]
    require(len(rows) == 16 and [int(r["matches"]) for r in keep] == [1044, 1064],
            "Unexpected count at 95 percent")
    print(got, end="")
    print("PASS: 532 pairs, all 16 subsets. One proper subset remains possible.")


def unfold(z, work):
    z.extractall(work)
    for name, origin in META["copies"].items():
        shutil.copyfile(work / origin, work / name)
    for folder, _, n in META["studies"]:
        lines = (work / folder / "SHA256SUMS.txt").read_text().splitlines()
        require(len(lines) == n, folder)
        for line in lines:
            sha, name = line.split("  ", 1)
            require(digest((work / folder / name).read_bytes()) == sha, name)
        print(f"Verified {n} files in {folder}", flush=True)


def previous(work, archives):
    if archives is None:
        archives = work / "archives"
        options = [v for k in ARCHIVES for v in ("--only", k)]
        run(ROOT, "reproduce/download_pr_artifacts.py", "--output", archives, *options)
    out = work / "prior.json"
    options = [v for table in PREVIOUS.values() for v in ("--table", table)]
    run(ROOT, "reproduce/pr_v9_tables.py", "--archives", archives, "--json", out, *options)
    records = json.loads(out.read_text())["tables"]
    return {key: records[old] if old in records else [records[old + k] for k in ("a", "b")]
            for key, old in PREVIOUS.items()}


def primary(path):
    run(path, "verify_theorem7.py")
    totals = []
    for name in ("verified", "verified1", "verified2"):
        rows = read(path / name / "source_counts.csv")
        require(len(rows) == len({r["source_sha"] for r in rows}) == 2000, name)
        totals.append([sum(int(r[a + "_" + b]) for r in rows)
                       for b in ("first", "complete") for a in ("blind", "catcma", "forest")])
    require(totals == [[278,764,830,242,672,749], [271,777,832,245,679,760],
                       [284,751,832,249,661,759]], "primary counts")
    masks = []
    for panel in ("first", "complete"):
        m = {int(r["mask"]): int(r["matches_codes"])
             for r in read(path / "verified/fixed_masks.csv") if r["panel"] == panel
             and r["matches_codes"] == r["matches_tensors"]}
        require(len(m) == 16, panel)
        masks.append([m[i] for i in [15,14,13,11,7]] +
                     [max(m[i] for i in m if i.bit_count() == k) for k in (1, 2)])
    require(masks == [[1660,1329,1368,1506,1607,1161,1453],
                      [26964,23424,23736,25284,26424,21516,24744]], "mask counts")
    return {"S15": totals, "S16": masks}


def validation(path):
    src = path / "records"
    out = path / "check"
    shutil.copytree(src, out)
    files = ("by_source.csv", "paired.csv", "cnn.csv", "curve.csv", "degree_examples.csv",
             "replication/confirm.json", "replication/by_source.csv")
    for f in files:
        (out / f).unlink()
    for job in ("summary", "extra", "degree_verify", "confirm", "confirm_forest"):
        args = ["--records"] if job == "confirm_forest" else []
        run(path, "code/" + job + ".py", *args, output=out)
    for f in files:
        compare(src / f, out / f)
    a, b = [read(out / k) for k in ("by_source.csv", "replication/by_source.csv")]
    panels = [r["sha256"] for key in ("panel.csv", "replication/panel.csv") for r in read(src / key)]
    initial = {r["source_sha"] for r in read(path.parent / "primary/verified/source_counts.csv")}
    require(len(a) == 2900 and len(b) == 1900 and len(set(panels)) == 4800
            and not initial.intersection(panels), "panel hashes")
    cases = read(out / "degree_examples.csv")
    degrees = []
    for group in ("C102", "STL"):
        subset = [r for r in cases if r["panel"] == group]
        degrees.append([sum(int(r["valid"]) for r in a if r["panel"] == group),
                        sum(int(r["net"]) == 0 for r in subset),
                        sum(int(r["net"]) == 1 for r in subset),
                        sum(int(r["original_correct"]) for r in subset)])
    for group in ("C102", "STL"):
        panel = [r for r in b if r["panel"] == group]
        degrees.append([sum(int(r["family"]) for r in panel),
                        sum(int(r["ResNet_verified"]) for r in panel),
                        sum(int(r["Mobile_verified"]) for r in panel),
                        sum(int(r[n + "_correct4"]) for r in panel for n in ("ResNet","Mobile"))])
    require(degrees == [[1999,0,6,4],[900,0,2,1],[999,1,2,2],[900,4,1,2]], "integer checks")
    budget = []
    control = read(out / "informed.csv")
    require(len(a) == len(control) and all(r["row"] == c["row"] and r["panel"] == c["panel"]
                                           for r,c in zip(a,control)), "informed rows")
    for correct in (False, True):
        for group in ("C102", "STL"):
            rows = [(r,c) for r,c in zip(a,control) if r["panel"] == group
                    and (not correct or int(r["forest_correct"]))]
            for limit in (4096,8192):
                counts = [sum(int(r[k]) <= limit for r,_ in rows)
                          for k in ("catcma","forest","flat64","weighted")]
                counts.append(sum(int(c["informed"]) <= limit for _,c in rows))
                budget.append([group, len(rows), limit] + counts)
    require([r[3:] for r in budget] == [
        [640,640,698,828,794], [771,844,887,992,879],
        [290,300,332,351,355], [342,368,396,435,386],
        [314,307,351,396,377], [379,394,430,469,415],
        [139,154,166,169,175], [168,179,191,201,190]], "search totals")
    paired = [r for r in read(out / "paired.csv") if int(r["cap"]) in (4096,8192)]
    return {"S17": budget, "S18": paired, "S19": read(out / "cnn.csv"),
            "S20": json.loads((out / "replication/confirm.json").read_text()), "S21": degrees}


def remaining(work):
    d, f, a = (work / k for k in ("deletion", "refit", "acquisition"))
    run(d, "screen.py", "--forest", "frozen.npz", "--csv", "screened.csv")
    run(d, "check.py", "frozen.npz", "checked.csv")
    compare(d / "full.csv", d / "screened.csv")
    compare(d / "S31.csv", d / "checked.csv")
    for panel in ("CIFAR-10.2", "STL-10"):
        for method in ("weighted", "informed"):
            sub = [int(r["mask"]) for r in read(d / "screened.csv")
                   if r["dataset"] == panel and r["search"] == method and int(r["compatible95"])]
            require(sorted(sub) == [7,15], "95 percent exclusions")
    run(f, "code/score.py")
    run(f, "code/analyse.py", "check")
    run(a, "code/check_access.py", "check")
    for p, original, n in [(f,"records/results",7), (a,"records/summary",4)]:
        names = list((p / original).glob("*.csv"))
        require(len(names) == n, original)
        for q in names:
            compare(q, p / "check" / q.name)
    require(len({r["tree_sha256"] for r in read(f / "records/fits.csv")}) == 30, "fits")
    matched = [r for r in read(f / "check/matched.csv") if
               (r["panel"], r["search"], r["mask"], r["control"]) == ("C102","weighted","11","zero")]
    require(len(matched) == 1 and int(matched[0]["matched_originals"]) == 942
            and int(matched[0]["best_matches"]) == 1795, "paired ceiling")
    rates = read(a / "check/retained.csv")
    require(all(float(r["adaptive"]) == 100 for r in rates), "fallback decisions")
    counts = [sum(int(r["omitted"]) for r in rates if r["set"] == "confirmation"
                  and int(r["group"]) % 2 == i) for i in range(2)]
    require(counts == [1760,1443], "omissions")
    return {"S22": read(d / "checked.csv"), "S23": read(f / "check/summary.csv"),
            "S24": read(f / "check/effects.csv"), "S25": {k: read(f / f"check/{k}.csv") for k in ("bounds", "search", "matched")},
            "S26": rates, "S27": read(a / "check/reads.csv"),
            "S28": read(a / "check/reads.csv"), "S29": {k: read(a / f"check/{k}.csv") for k in ("elapsed","paired")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for key in ("example", "extended", "all"):
        mode.add_argument("--" + key, action="store_true")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--bundle", type=Path, help="Local copy of the complete V9.8 data ZIP")
    parser.add_argument("--archives", type=Path, help="Folder containing the eleven earlier ZIPs")
    args = parser.parse_args()
    require(__debug__, "Run Python without -O")
    if args.example:
        with source(args.bundle) as z, tempfile.TemporaryDirectory() as temp:
            for name in ("example.csv", "example_results.csv", "select_inputs.py"):
                z.extract("deletion/" + name, temp)
            example(Path(temp) / "deletion")
        return
    require(args.work is not None, "Use --work with a new or empty directory")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    require(not any(work.iterdir()), "Working directory must be empty")
    with source(args.bundle) as z:
        unfold(z, work)
    report = previous(work, args.archives.resolve() if args.archives else None) if args.all else {}
    report.update(primary(work / "primary"))
    report.update(validation(work / "validation"))
    report.update(remaining(work))
    require(len(report) == (35 if args.all else 15), "incomplete record map")
    (work / "checked.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: checked the archived inputs and calculations for {len(report)} tables.")
    print("Fresh searches, model training and new timings are separate. See reproduce/V98.md.")


if __name__ == "__main__":
    main()
