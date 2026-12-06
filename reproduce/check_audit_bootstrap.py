"""Rebuild paired audit intervals from the archived per-photograph arrays."""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def verify_panel(results, panel, budget, seed, published):
    directory = results / panel
    with (directory / "summary.csv").open(newline="", encoding="utf-8") as file:
        cohort = list(csv.DictReader(file))
    rows = [r for r in cohort if r["status"] != "ineligible"]
    assert len({r["source"] for r in cohort}) == len(cohort)
    assert len({r["tie"] for r in rows}) == len(rows)
    assert {p.stem for p in directory.glob("*.npz") if p.stem.isdecimal()} == {r["source"] for r in rows}
    errors = []
    for row in rows:
        with np.load(directory / (row["source"] + ".npz"), allow_pickle=False) as arrays:
            held, train = arrays["held"], arrays["train"]
            actual = arrays["actual"]
            assert held.shape == (128, 4) and actual.shape == (128,)
            held_set = set(map(tuple, held.tolist()))
            assert len(held_set) == 128 and held_set.isdisjoint(map(tuple, train.tolist()))
            assert (0, 0, 0, 0) not in held_set
            assert int(row["grid"]) == len(train)
            grid_winners = arrays["logits"].argmax(axis=1)
            cv = np.mean(grid_winners != arrays["label_cv_prediction"])
            assert np.isclose(cv, float(row["cv_error"]), rtol=0, atol=1e-14)
            counts = []
            for name in ("label_prediction", "logit_prediction"):
                assert arrays[name].shape == (128,)
                counts.append(int(np.count_nonzero(actual != arrays[name])))
            assert counts == [int(row["errors"]), int(row["errors_logits"])]
            errors.append(counts)
    errors = np.array(errors)
    rules = list(published["comparisons"])
    def key(i, rule):
        row = rows[i]
        if rule == "certificate_cv":
            return -int(row["certificate"]), -float(row["cv_error"]), row["tie"]
        return -float(row[rule]), row["tie"]
    orders = {rule: np.array(sorted(range(len(rows)), key=lambda i: key(i, rule))) for rule in rules}
    rng = np.random.default_rng(seed)
    categories = np.array([int(r["label"]) for r in rows])
    multiplicities = np.zeros((5000, len(rows)), dtype=np.int16)
    for category in sorted(set(categories)):
        indices = np.flatnonzero(categories == category)
        multiplicities[:, indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=5000)
    totals, entrants = {}, {}
    for rule in rules:
        order = orders[rule]
        original = set(order[:budget].tolist())
        entering = set()
        totals[rule] = np.empty((len(multiplicities), 2), dtype=int)
        for i, draw in enumerate(multiplicities):
            selection = np.repeat(order, draw[order])[:budget]
            assert len(selection) == budget
            totals[rule][i] = errors[selection].sum(axis=0)
            entering.update(set(selection.tolist()) - original)
        entrants[rule] = len(entering)
        assert errors[order[:budget]].sum(axis=0).tolist() == published["comparisons"][rule]["errors"]
        assert [int(rows[j]["source"]) for j in order[:budget]] == published["comparisons"][rule]["sources"]
    intervals = {}
    for rule in rules:
        paired = (totals["certificate_cv"] - totals[rule]) * (100 / (128 * budget))
        intervals[rule] = np.percentile(paired, [2.5, 97.5], axis=0).T.tolist()
        np.testing.assert_allclose(intervals[rule], published["comparisons"][rule]["ci_pp"], atol=1e-12, rtol=0)
    return {"panel": panel, "sources": len(cohort), "eligible": len(rows),
            "held_decisions": 128 * len(rows), "budget": budget, "draws": 5000,
            "additional_distinct_sources_entering_resamples": entrants,
            "paired_percentile_intervals_pp": intervals}


if __name__ == "__main__":
    results = Path(sys.argv[1])
    archived = {r["panel"]: r for r in json.loads((results / "audit_summary.json").read_text())}
    report = [verify_panel(results, panel, budget, seed, archived[panel])
              for panel, budget, seed in [("external", 40, 20261206), ("confirmation", 20, 20261207)]]
    print(json.dumps(report, indent=2))
