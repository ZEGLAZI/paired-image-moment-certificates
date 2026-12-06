"""Reproduce the numeric entries of the seven main tables and four appendix tables."""

import argparse
from contextlib import ExitStack
import fnmatch
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD = "https://github.com/ZEGLAZI/paired-image-moment-certificates/releases/download/cviu-v1.19/"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locate(name, expected, directories):
    for folder in directories:
        target = folder / name
        if target.is_file():
            if digest(target) != expected:
                raise ValueError(f"{target} differs from the release checksum.")
            return target
    folder = directories[0]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    print(f"Downloading {name}", flush=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
            temporary = Path(out.name)
            with urlopen(DOWNLOAD + name, timeout=120) as source:
                shutil.copyfileobj(source, out)
        if digest(temporary) != expected:
            raise ValueError(f"Downloaded bytes differ for {name}.")
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def frame(archive, name, **options):
    with archive.open(name) as stream:
        compression = "gzip" if name.endswith(".gz") else None
        return pd.read_csv(stream, compression=compression, **options)


def collect(archive, pattern):
    names = sorted(n for n in archive.namelist()
                   if fnmatch.fnmatchcase(n, pattern) and archive.getinfo(n).file_size > 5)
    return pd.concat([frame(archive, n) for n in names], ignore_index=True)


def native(studies):
    s7 = studies["S7"]
    cols = [h + "_" + flag for h in ("affine", "forest") for flag in ("switch", "center", "robust")]
    data = frame(s7, "results/candidates.csv.gz", usecols=["source", "mode", "method"] + cols)
    times = frame(s7, "results/runtime_and_identity.csv")
    audit = frame(s7, "results/integer_audit.csv")
    cases, timings = [], []
    for mode in ("disjoint", "sliding"):
        for head in ("affine", "forest"):
            for method in ("native", "prouhet", "flow"):
                candidates = data[(data["mode"] == mode) & (data.method == method)]
                flags = [head + "_" + k for k in ("switch", "center", "robust")]
                cases.append(candidates.groupby("source")[flags].max().sum().tolist())
                if head == "forest":
                    continue
                t = times[(times["mode"] == mode) & (times.method == method)].set_index("source")
                if len(t) != 200 or not t.index.is_unique:
                    raise ValueError("Incomplete source-level timing panel")
                if method == "flow":
                    seconds = t.generator_and_control_cpu + t.flow_synthesis_cpu + t.score_cpu
                else:
                    a = audit[(audit["mode"] == mode) & (audit.method == method)].set_index("source")
                    seconds = a.generation_cpu + t.score_cpu
                if len(seconds) != 200 or seconds.isna().any():
                    raise ValueError("Missing timing observation")
                timings.append([candidates.source.nunique(), len(candidates), round(seconds.median(), 2)])
    return {"1a": cases, "1b": timings}


def transfer(studies):
    s4 = studies["S4"]
    f = frame(s4, "S4/results/native/frozen_transfer_cases.csv")
    f = f[(f.source_bank == "sliding") & (f.source_head == "affine")]
    rows = []
    for bank, head in (("native", "affine"), ("native", "forest"), ("sliding", "forest")):
        selected = f[(f.destination_bank == bank) & (f.destination_head == head)]
        rows.append(selected[["matching", "same_winners", "both_robust"]].sum().tolist())
    fixed = frame(s4, "S4/results/native/fixed_bank_cases.csv")
    for head in ("affine", "forest"):
        selected = fixed[(fixed.source_head == "affine") & (fixed.destination_head == head)]
        matched = selected.native_tensors_checked.eq(1) & selected.target_increased.eq(1)
        rows.append([matched.sum(), selected.same_winners.sum(), selected.both_robust.sum()])
    return {"2": rows}


def degrees(studies):
    rows = []
    for panel in ("discovery", "confirmation", "external"):
        folder = f"results/dense/{panel}"
        a, b = [frame(studies["S5"], f"{folder}/{net}/summary.csv").set_index("source").sort_index()
                for net in ("net20", "net56")]
        if not a.index.equals(b.index) or not a.index.is_unique or not a.screen.equals(b.screen):
            raise ValueError(f"ResNet source sets or screens differ for {panel}")
        left, right = a.status.eq("exactly_four"), b.status.eq("exactly_four")
        rows.append([len(a), a.screen.sum(), left.sum(), right.sum(), (left & right).sum()])
    return {"3": rows}


def audit_network(studies):
    rules = ("flip", "orbit_fraction", "negative_margin", "grid_fraction", "cv_error", "certificate_cv")
    columns = []
    for panel, eligible, budget in (("external", 397, 40), ("confirmation", 200, 20)):
        base = f"results/{panel}"
        records = frame(studies["S6"], f"{base}/summary.csv")
        records = records[records.status != "ineligible"].copy()
        if len(records) != eligible or not records.source.is_unique:
            raise ValueError(f"Incomplete held-out panel {panel}")
        errors = []
        for row in records.itertuples():
            blob = studies["S6"].read(f"{base}/{row.source}.npz")
            with np.load(io.BytesIO(blob), allow_pickle=False) as preds:
                truth = preds["actual"]
                predicted = preds["label_prediction"]
                if truth.shape != (128,) or truth.shape != predicted.shape:
                    raise ValueError(f"Incomplete held-out grid for source {row.source}")
                errors.append(np.count_nonzero(truth != predicted))
        if not np.array_equal(records.errors.to_numpy(), errors):
            raise ValueError(f"Held-out disagreements differ for {panel}")
        records["measured"] = errors
        counts = []
        for rule in rules:
            score = ["certificate", "cv_error"] if rule == "certificate_cv" else [rule]
            ranked = records.sort_values(score + ["tie"], ascending=[False] * len(score) + [True])
            counts.append(ranked.measured.iloc[:budget].sum())
        columns.append(counts)
    return {"4": list(map(list, zip(*columns)))}


def wavelet(studies):
    recipes = frame(studies["S8"], "wave/recipes.csv")
    frames = []
    for (panel, specimen), batch in recipes.groupby(["panel", "specimen"]):
        measured = frame(studies["S8"], f"wave/results/{panel}_{specimen}.csv")
        keys = ["panel", "specimen", "row", "method", "target"]
        wanted = batch.rename(columns={"group": "target"})[keys].reset_index(drop=True)
        if not wanted.equals(measured[keys]) or not measured.row.is_unique:
            raise ValueError(f"Recipes differ for {panel}/{specimen}")
        frames.append(measured)
    ref = pd.concat(frames, ignore_index=True)
    if len(ref) != 5968:
        raise ValueError("Incomplete reference comparison")
    drexel = pd.concat([collect(studies["S2"], f"jws_lumi/results/{kind}/*_trials.csv")
                        for kind in ("continuous", "covariance")], ignore_index=True)
    historical = {"Drexel": drexel[drexel.object != "Bark"],
                  "KTH": collect(studies["S1"], "external/results/*_trials.csv")}
    rows = []
    for panel, trials in historical.items():
        for method in ("gradient", "covariance", "projected"):
            r = ref[(ref.panel == panel) & (ref.method == method)]
            old = trials[trials.method == method]
            if len(old) != len(r):
                raise ValueError(f"Historical candidate count differs for {panel}/{method}")
            counts = [r.loc[r[col] == 1, "specimen"].nunique() for col in ("switch", "swap", "certified", "stable")]
            rows.append([len(r), *counts, old.loc[old.smooth_primary == 1, "object"].nunique()])
    return {"5": rows}


def photos(studies):
    s3 = studies["S3"]
    counts = collect(s3, "photographs/study/audit/*_counts.csv")
    decisions = collect(s3, "photographs/study/audit/*_decisions.csv.gz")
    rows = []
    for model in ("JWS", "Prototype"):
        for panel in ("Drexel", "KTH"):
            source = counts[(counts.model == model) & (counts.panel == panel)]
            d = decisions[(decisions.model == model) & (decisions.panel == panel)]
            good = d.loc[d.segment == "yes", ["specimen", "a", "b"]].drop_duplicates()
            rows.append([source.correct_error.sum(), d.cross.sum(), len(good),
                         good.specimen.nunique(), source.specimen.nunique()])
    return {"6": rows}


def lighting(studies):
    keys = ["category", "instance", "elevation", "azimuth", "a", "b"]
    rows = []
    for model in ("affine_fourth", "polynomial_fourth", "full_affine_fourth"):
        for camera in (0, 1):
            base = f"S4/results/audit/{model}_c{camera}"
            pairs = frame(studies["S4"], base + "_pairs.csv.gz")[keys]
            targets = frame(studies["S4"], base + "_targets.csv.gz")
            flags = targets[keys].assign(swap=targets.swap > 1e-8, two=targets.two == "yes",
                                          six=targets.six == "yes").groupby(keys).any()
            if pairs.duplicated().any() or not flags.index.isin(pd.MultiIndex.from_frame(pairs)).all():
                raise ValueError(f"Source identities differ for {model}/{camera}")
            d = pairs.join(flags.astype("boolean"), on=keys)
            flags = d[["swap", "two", "six"]].fillna(False)
            identities = d.loc[flags.six, ["category", "instance"]].drop_duplicates()
            rows.append([len(d), *flags.sum().tolist(), len(identities)])
    return {"7": rows}


def encodings(studies):
    records = frame(studies["S1"], "verification/reference_results/encoding.csv")
    rows = []
    for encoding in ("original", "rgb8", "rgb16", "symmetric8", "symmetric16"):
        group = records[records.encoding == encoding]
        rows.append([(group.winner_a != group.winner_b).sum(),
                     *[group.loc[group.panel == p, "certified"].sum() for p in ("Drexel", "KTH")]])
    return {"B.1": rows}


def recorded_paths(studies):
    s1, s2 = studies["S1"], studies["S2"]
    drexel = collect(s2, "jws_lumi/results/natural/*_endpoints.csv")
    kth = collect(s1, "external/results/*_pairs.csv")
    boundaries = collect(s2, "jws_lumi/results/natural/*_boundaries.csv")
    gains = collect(s2, "jws_lumi/results/confirmation/*_lamp.csv")
    rows = []
    for d, col in ((drexel, "class_switch"), (kth, "class_switch"), (boundaries, "class_switch"),
                   (gains[gains.bits == 8], "crossing"), (gains[gains.bits == 16], "crossing")):
        rows.append([len(d), *d[[col, "exact", "primary"]].sum().tolist()])
    return {"B.2": rows}


def galleries(studies):
    rows = []
    for scene in ("Igneous", "Drexel", "Meta", "COIL"):
        s1 = studies["S1"]
        prefix = f"jws_measure/results/{scene}"
        q = frame(s1, prefix + "_first.csv")
        cost = frame(s1, prefix + "_verified.csv")
        control = frame(s1, f"jws_audit/results/{scene}.csv")
        if not np.array_equal(cost.lower, cost.upper):
            raise ValueError(f"Unequal minimum-cost bounds for {scene}")
        stops = control.aff_depth3.eq(1) | control.lp.eq(1)
        rows.append([q.object.nunique(), len(q), (q.full == q.object).sum(), stops.sum(),
                     q.status.eq(1).sum(), q.status.eq(2).sum(), round(cost.upper.mean(), 2)])
    return {"B.3": rows}


def platforms(studies):
    columns = []
    for folder, prefix in (("reference_results", "archived_"), ("platform/Windows_PyTorch_2_8", ""),
                           ("platform/Windows_PyTorch_2_13", ""), ("reference_results", "")):
        base = "verification/" + folder
        e = frame(studies["S1"], base + "/encoding.csv")
        d = frame(studies["S1"], base + "/native.csv")
        certified = prefix + "certified"
        col = [e.loc[(e.encoding == enc) & (e.panel == panel), certified].sum()
               for enc in ("original", "symmetric16") for panel in ("Drexel", "KTH")]
        ordered = (d[prefix + "winner_a"] == d.archived_winner_a) & (d[prefix + "winner_b"] == d.archived_winner_b)
        columns.append(col + [d[certified].sum(), (ordered & d[certified].eq(1)).sum()])
    return {"C.1": list(map(list, zip(*columns)))}


TABLES = {
    "1": (native, ["S7"]), "2": (transfer, ["S4"]), "3": (degrees, ["S5"]),
    "4": (audit_network, ["S6"]), "5": (wavelet, ["S1", "S2", "S8"]),
    "6": (photos, ["S3"]), "7": (lighting, ["S4"]), "B.1": (encodings, ["S1"]),
    "B.2": (recorded_paths, ["S1", "S2"]), "B.3": (galleries, ["S1"]), "C.1": (platforms, ["S1"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", nargs="+", type=Path, default=[Path("archives")],
                        help="Directory holding the eight ZIP files (default: archives). Missing files are downloaded.")
    parser.add_argument("--table", choices=TABLES, help="Print and check just this table.")
    options = parser.parse_args()
    chosen = [options.table] if options.table else list(TABLES)
    needed = {study for table in chosen for study in TABLES[table][1]}
    expected = json.loads((ROOT / "reproduce/article_values.json").read_text(encoding="utf-8"))
    manifest = (ROOT / "reproduce/article_archives.sha256").read_text(encoding="utf-8-sig")
    with ExitStack() as stack:
        studies = {}
        for line in manifest.splitlines():
            checksum, name = line.split()
            study = name.split("_")[0]
            if study in needed:
                path = locate(name, checksum, options.archives)
                studies[study] = stack.enter_context(ZipFile(path))
        for table in chosen:
            for section, values in TABLES[table][0](studies).items():
                spec = expected[section]
                if not np.array_equal(values, spec["values"]):
                    raise ValueError(f"Table {section} differs from the article. Measured values: {values}")
                print(f"\nTable {section}   " + " | ".join(spec["columns"]))
                for label, row in zip(spec["labels"], values, strict=True):
                    print(f"{label}: " + " | ".join(f"{n:g}" for n in row))
    print(f"\nVerified {len(chosen)} manuscript table(s).")


if __name__ == "__main__":
    main()
