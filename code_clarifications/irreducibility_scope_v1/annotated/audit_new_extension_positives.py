"""Read-only independent replay of frozen phase7 extension positives.

No constructor is called. Only completed source archives are read. Each unique
ordered pixel pair receives exact tensor, budget and affine-margin checks in
addition to the frozen verifier. Every archive row is accounted for, including
duplicates. Selected positive witnesses receive an exact modular cubic-rank
certificate; failure of this rank test is reported as inconclusive.

SCOPE CLARIFICATION: all unit-weight subcollisions retain occurrence
membership in the original A and B branches. The legacy output key
irreducible_even_after_reassignment_certified denotes selection without
a prior matching, not transfers between branches. The structured binary
test makes no assertion excluding all ternary signed relations.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from flint import fmpz_mat

OUT = Path(__file__).resolve().parent
HERE = OUT.parent
BASE = HERE.parent
sys.path[:0] = [str(HERE), str(BASE / "phase6")]
from development_data import verifier_module, sha256_file
from math_real_witness_audit import (affine_rank, direct_affine_bound,
                                     encoded, exact_ratio)
from math_support_controls import moment_matrix
from structured_trade_certificate import certify as certify_structured_trade

PRIME = 1_000_003
SOURCE_CAP = 63_168
PAIR_CAP = 19_975
BANKS = {
    "original": ("primary50", BASE / "data/S4/results/native"),
    "analytic": ("secondary20", BASE / "phase5/analytic_rgb_haar"),
}


class AuditFailure(AssertionError):
    pass


def require(condition, message):
    if not condition:
        raise AuditFailure(message)


def integer_sse(a, b):
    return sum((int(x) - int(y)) ** 2 for x, y in zip(a.flat, b.flat))


def pixel_hash(a, b):
    return hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest()


def modular_rank_certificate(matrix, prime=PRIME):
    """Integer field elimination with an independently checked pivot minor."""
    original = np.asarray(matrix % prime, dtype=np.int64)
    require(prime == PRIME and prime * prime < 2**63, "Unexpected rank modulus")
    a = original.copy()
    row_indices = np.arange(len(a))
    rank = 0
    rows, columns = [], []
    for column in range(a.shape[1]):
        candidates = np.flatnonzero(a[rank:, column])
        if not len(candidates):
            continue
        row = rank + int(candidates[0])
        a[[rank, row]] = a[[row, rank]]
        row_indices[[rank, row]] = row_indices[[row, rank]]
        rows.append(int(row_indices[rank]))
        columns.append(column)
        inverse = pow(int(a[rank, column]), -1, prime)
        a[rank] = a[rank] * inverse % prime
        for i in range(rank + 1, len(a)):
            if a[i, column]:
                a[i] = (a[i] - a[i, column] * a[rank]) % prime
        rank += 1
        if rank == len(a):
            break
    # Direct exact determinant of the selected square integer minor. Its
    # reduction modulo the prime provides a compact, checkable rank witness.
    if rank:
        minor = original[np.ix_(rows, columns)]
        determinant_mod = int(fmpz_mat(minor.tolist()).det() % prime)
        require(determinant_mod != 0, "Selected rank minor vanished")
    else:
        determinant_mod = 1
    return dict(prime=prime, rank=rank, pivot_rows=rows, pivot_columns=columns,
                nonzero_minor_determinant_mod=determinant_mod)


def audit_pair(engine, sid, cell, a, b):
    require(a.dtype == b.dtype == np.uint8, "Pixels are not native uint8")
    require(a.shape == b.shape == (32, 32, 3), "Unexpected image shape")
    require(sid in engine.source_index and 0 <= cell < 4, "Invalid source or cell")
    index = engine.source_index[sid]
    source, label = engine.images[index], int(engine.labels[index])
    costs = [integer_sse(x, source) for x in (a, b)]
    pair_cost = integer_sse(a, b)
    require(max(costs) <= SOURCE_CAP, "Source budget exceeded")
    require(0 < pair_cost <= PAIR_CAP, "Pair budget invalid")

    native, W = engine.native, engine.W
    patches = native.patches(np.stack((a, b, source))).reshape(3, 4, 64, 12).astype(np.int64)
    pa, pb, ps = patches
    ya, yb = pa @ W.T, pb @ W.T
    pixel_active = np.any(pa != pb, axis=-1)
    response_active = np.any(ya != yb, axis=-1)
    require(not np.any(response_active[np.arange(4) != cell]),
            "Extension changes responses outside the declared contrast cell")
    residuals = []
    for c in range(4):
        # Complete raw moment tensors: all 1+8+36+120 monomials, not only
        # the deployed means and covariance coordinates.
        ma = moment_matrix(ya[c].astype(object), 3).sum(1)
        mb = moment_matrix(yb[c].astype(object), 3).sum(1)
        residual = ma - mb
        require(not np.any(residual), f"Full moments fail in cell {c}")
        residuals.append(dict(cell=c,components_including_mass=len(residual),
                              maximum_absolute_residual="0"))

    raw = native.descriptor(np.stack((a, b)), W)
    codes = native.input_int(raw, engine.pre)
    target = 176 + cell
    changed = np.flatnonzero(codes[0] != codes[1]).tolist()
    require(changed == [target], "Exactly the declared target code must differ")
    ratios = [exact_ratio(y[cell]) for y in (ya, yb)]
    require(ratios[0] != ratios[1], "Exact radial fourth-order ratio did not change")

    direct = [direct_affine_bound(code, engine.models["affine"], target,
                                 engine.D, engine.C) for code in codes]
    require(all(x["strict"] and x["passes_strict_threshold"] for x in direct),
            "An exact all-rival robust margin failed")
    winners = [x["winner"] for x in direct]
    require(winners[0] != winners[1] and sum(x == label for x in winners) == 1,
            "Winner/official-label condition failed")

    independent = engine.evaluate_batch([sid], a[None], b[None], cell=[cell]).rows[0]
    require(independent["affine_robust"] and independent["moments_equal"] and
            independent["single_coordinate_matched"], "Frozen verifier disagreed")
    require([independent["sse_a"], independent["sse_b"]] == costs and
            independent["sse_pair"] == pair_cost, "Independent cost mismatch")
    for branch, check in zip(("a", "b"), direct):
        require(independent[f"affine_winner_{branch}"] == check["winner"], "Winner mismatch")
        require(independent[f"affine_margin_{branch}_n"] == int(check["minimum_numerator"]),
                "Exact robust margin mismatch")
        require(independent["affine_margin_den"] == int(check["denominator"]),
                "Exact robust denominator mismatch")

    # Distinguish contrast support from all edits relative to the source.
    active_costs = [integer_sse(x[pixel_active], ps[pixel_active]) for x in (pa, pb)]
    common_costs = [costs[i] - active_costs[i] for i in range(2)]
    require(common_costs[0] == common_costs[1], "Common-context cost mismatch")
    record = dict(source=sid, label=label, cell=cell, source_sse=costs,
        maximum_source_sse=max(costs), pair_sse=pair_cost,
        native_pixels=True, full_moment_residuals=residuals,
        pixel_contrast_counts_by_cell=pixel_active.sum(1).tolist(),
        response_contrast_counts_by_cell=response_active.sum(1).tolist(),
        response_active_indices=np.flatnonzero(response_active[cell]).tolist(),
        response_active_count=int(response_active.sum()),
        pixel_active_count=int(pixel_active.sum()),
        source_changed_counts_a_by_cell=np.any(pa != ps, axis=2).sum(1).tolist(),
        source_changed_counts_b_by_cell=np.any(pb != ps, axis=2).sum(1).tolist(),
        active_source_sse=active_costs, common_context_source_sse=common_costs[0],
        exact_target_ratios=[encoded(x) for x in ratios],
        actual_target_codes=[int(x) for x in codes[:, target]],
        target_tick_gap=abs(int(codes[0, target]) - int(codes[1, target])),
        changed_model_coordinates=changed, other179codes_identical=True,
        exact_affine_bounds=direct, robust_winners=winners,
        exactly_one_winner_matches_source_label=True,
        verifier_matches_independent_scores_costs_and_moments=True,
        all_checks_pass=True)
    return record


def cubic_certificate(engine, entry, a, b, pairing_candidates=()):
    """Check a realized trade with fixed original A/B membership.

    Candidate pairings index rows within each branch. The signed moment
    relation always has +1 on A and -1 on B. The legacy reassignment
    flags retain this scope and the original output schema.
    """
    cell = entry["cell"]
    pp = engine.native.patches(np.stack((a, b))).reshape(2, 4, 64, 12).astype(np.int64)
    yy = pp @ engine.W.T
    active = np.flatnonzero(np.any(yy[0, cell] != yy[1, cell], axis=1))
    aa, bb = yy[0, cell, active], yy[1, cell, active]
    n = len(active)
    matrix = moment_matrix(np.concatenate((aa, bb)).astype(object), 3)
    # Branch signs are fixed in the unsigned moment frame [A, B].
    relation = np.asarray([1] * n + [-1] * n, dtype=object)
    require(not np.any(matrix @ relation), "Cubic full sign relation failed")
    rank = modular_rank_certificate(matrix)
    require(rank["rank"] <= 2 * n - 1, "Rank conflicts with exact relation")
    certified = rank["rank"] == 2 * n - 1
    ra, rb = affine_rank(aa), affine_rank(bb)
    require(ra == rb, "Moment-matched affine ranks differ")
    out = dict(source=entry["source"], cell=cell, response_active_count=n,
        response_active_indices=active.tolist(), active_response_affine_rank=ra,
        homogeneous_cubic_shape=list(matrix.shape), homogeneous_cubic_rank_certificate=rank,
        exact_full_signed_relation=True,
        irreducible_even_after_reassignment_certified=certified,
        status="CERTIFIED_IRREDUCIBLE" if certified else "RANK_TEST_INCONCLUSIVE",
        signed_atom_responses=np.concatenate((aa, bb)).tolist(),
        sign_relation=relation.tolist(),
        scope="Irreducibility of this realized target-cell response trade, after cancellation of pointwise equal responses; not minimality of support among all successful pairs for this source.")
    if certified:
        out["proof"] = ("The exact sign relation gives rational rank at most 2n-1. "
            "The nonzero minor modulo the prime gives rank at least 2n-1 over Q. "
            "Thus the nullspace is one-dimensional; a proper balanced 0/1 subset "
            "relation cannot be proportional to the full sign relation.")
        out["irreducibility_proof_method"]="one-dimensional rational moment kernel"
    elif pairing_candidates:
        position={int(global_index):i for i,global_index in enumerate(active)}
        attempts=[]
        for pairing in sorted(pairing_candidates):
            if any(int(i) not in position for pair in pairing for i in pair):
                attempts.append(dict(status="INCONCLUSIVE_GEOMETRY",reason="Proposed pairing contains a cancelled occurrence"))
                continue
            local=[[position[int(i)] for i in pair] for pair in pairing]
            check=certify_structured_trade(aa,bb,local,rank,max_pairs=16)
            check["original_cell_pairing"]=[list(pair) for pair in pairing]
            attempts.append(check)
            if check.get("irreducible_certified"):
                out.update(status="CERTIFIED_IRREDUCIBLE_STRUCTURED",
                    irreducible_even_after_reassignment_certified=True,
                    irreducibility_proof_method="complete structured rational kernel plus exhaustive binary subset exclusion",
                    proof="The verified geometry gives an explicit moment-kernel subspace. The matching certified rank proves it is the entire rational kernel. Every unit-weight subcollision selected within the original A and B branches, without changing branch membership or imposing a prior matching, must therefore be a binary subset of complete pairs, and the complete exact subset enumeration excludes each proper one.")
                break
            if check.get("reducible_certified"):
                out.update(status="CERTIFIED_REDUCIBLE",reducible_subcollision_certified=True)
                break
        out["structured_trade_attempts"]=attempts
    # A trade can be irreducible after cancellation yet admit a different
    # decomposition when common occurrences are reintroduced. Verify a
    # sufficient direct-sum condition on the complete target cell as well.
    shared=np.flatnonzero(np.all(yy[0,cell]==yy[1,cell],axis=1))
    common_groups=defaultdict(list)
    for i in shared:
        common_groups[tuple(map(int,yy[0,cell,i]))].append(int(i))
    common_points=list(common_groups)
    extension=dict(common_occurrences=len(shared),distinct_common_responses=len(common_points),
        common_response_multiplicities=[len(common_groups[p]) for p in common_points],
        common_response_positions=[common_groups[p] for p in common_points],
        distinct_common_response_vectors=[list(p) for p in common_points],
        status="INCONCLUSIVE_ACTIVE_RANK",no_common_response_catalysis_certified=False)
    if out["irreducible_even_after_reassignment_certified"]:
        # Both proof methods certify the exact rational active rank at the
        # reported modular value by matching independently established upper
        # and lower bounds.
        exact_active_rank=rank["rank"]
        if common_points:
            augmented=np.concatenate((matrix,moment_matrix(np.asarray(common_points,dtype=object),3)),axis=1)
        else:
            augmented=matrix
        augmented_rank=modular_rank_certificate(augmented)
        required=exact_active_rank+len(common_points)
        require(augmented_rank["rank"]<=required,"Augmented rank contradicts its exact upper bound")
        extension.update(exact_active_rank=exact_active_rank,required_augmented_rank=required,
            augmented_monomial_shape=list(augmented.shape),augmented_rank_certificate=augmented_rank)
        if augmented_rank["rank"]==required:
            extension.update(status="CERTIFIED_NO_COMMON_RESPONSE_CATALYSIS",
                no_common_response_catalysis_certified=True,
                every_balanced_subcollision_contains_all_or_none_of_active_occurrences=True,
                proof="Distinct common columns are linearly independent modulo the active column span. Every subcollision therefore has zero net coefficient on each common response and an active relation in the certified active kernel. Unit-weight active irreducibility forces the latter to select either all active A/B occurrences or none, with arbitrary selection of common occurrences within their original branches.")
        else:
            extension.update(status="INCONCLUSIVE_COMMON_EXTENSION",
                reason="The sufficient rank increment was not certified; no decomposition or catalysis is inferred.")
    out["common_response_extension_certificate"]=extension
    return out


def nested_values(metadata, key):
    values = []
    if isinstance(metadata, dict):
        if key in metadata:
            values.append(metadata[key])
        for value in metadata.values():
            if isinstance(value, (dict, list)):
                values.extend(nested_values(value, key))
    elif isinstance(metadata, list):
        for value in metadata:
            if isinstance(value, (dict, list)):
                values.extend(nested_values(value, key))
    return values


def audit_bank(bank, require_complete=False):
    start, cpu = time.perf_counter(), time.process_time()
    panel_name, model_dir = BANKS[bank]
    freeze_path = HERE / "fresh_validation/freeze.json"
    freeze = json.loads(freeze_path.read_text())
    require(freeze["banks"][bank]["panel"] == panel_name, "Frozen bank/panel assignment changed")
    frozen_checked = 0
    for relative, expected in freeze["dependencies_sha256"].items():
        require(sha256_file(BASE / relative) == expected, f"Frozen dependency changed: {relative}")
        frozen_checked += 1
    for name, expected in freeze["banks"][bank]["hashes"].items():
        require(sha256_file(model_dir / name) == expected, f"Frozen model changed: {name}")
        frozen_checked += 1
    run = HERE / "fresh_validation" / f"run_{bank}"
    summary_path = run / "summary.json"
    complete = summary_path.exists()
    require(not require_complete or complete, f"{bank}: run has not completed")
    final = json.loads(summary_path.read_text()) if complete else None
    archives = sorted((run / "extension").glob("source_*/all_witnesses.npz"))
    archives = [p for p in archives if (p.parent / "done.json").exists()]
    if complete:
        expected = set(map(int, final["extension_attempted_sources"]))
        observed = {int(p.parent.name.removeprefix("source_")) for p in archives}
        require(expected == observed, "Final extension source archives are incomplete")
    panel = HERE / "fresh_validation" / f"{panel_name}.npz"
    manifest = HERE / "fresh_validation" / f"{panel_name}_manifest.json"
    require(sha256_file(panel) == freeze["panels"][panel_name]["panel_sha256"], "Frozen panel bytes changed")
    require(sha256_file(manifest) == freeze["panels"][panel_name]["manifest_sha256"], "Frozen manifest bytes changed")
    engine = verifier_module().NativePairEvaluator(panel=panel, model_dir=model_dir,
        panel_manifest=manifest, panel_role=f"independent_frozen_phase7_audit:{bank}",
        heads=("affine",), source_cap=SOURCE_CAP, pair_cap=PAIR_CAP)
    require(len(engine.sources) == (50 if bank == "original" else 20), "Panel count changed")
    unique, references, archive_info, pixels = [], [], [], {}
    pairing_candidates=defaultdict(set)
    cache = {}
    for path in archives:
        digest = sha256_file(path)
        source_expected = int(path.parent.name.removeprefix("source_"))
        with np.load(path, allow_pickle=False) as z:
            require(len(z["source"]) == len(z["cell"]) == len(z["a"]) == len(z["b"]),
                    "Archive row counts differ")
            count = len(z["source"])
            for row in range(count):
                sid, cell = int(z["source"][row]), int(z["cell"][row])
                require(sid == source_expected, "Archive/source-directory mismatch")
                a, b = z["a"][row].copy(), z["b"][row].copy()
                metadata = json.loads(str(z["metadata"][row]))
                pair_digest = pixel_hash(a, b)
                key = (sid, cell, pair_digest)
                if key not in cache:
                    result = audit_pair(engine, sid, cell, a, b)
                    index = len(unique)
                    result.update(unique_index=index, ordered_pixels_sha256=pair_digest,
                                  first_archive=str(path.relative_to(BASE)), first_row=row)
                    cache[key] = index
                    unique.append(result)
                    pixels[index] = (a, b)
                index = cache[key]
                for candidate in nested_values(metadata,"pairs"):
                    try:
                        normalized=tuple(tuple(int(i) for i in pair) for pair in candidate)
                    except (TypeError,ValueError):
                        continue
                    if normalized and all(len(pair)==2 for pair in normalized):
                        pairing_candidates[index].add(normalized)
                reference = dict(archive=str(path.relative_to(BASE)), row=row,
                    source=sid, cell=cell, unique_index=index,
                    pool_sizes_in_metadata=sorted(set(map(int,nested_values(metadata,"pool_size")))),
                    active_caps_in_metadata=sorted(set(map(int,nested_values(metadata,"active_cap")))))
                references.append(reference)
        require(sha256_file(path) == digest, "Input archive changed during audit")
        archive_info.append(dict(path=str(path.relative_to(BASE)),sha256=digest,rows=count,
                                 source=source_expected))

    # Selection is fixed before outcomes: minimum source cost, minimum support,
    # and minimum source cost at each observed positive support size. This is
    # postprocessing of witnesses only; it creates no new search proposals.
    groups = defaultdict(list)
    for record in unique:
        groups[record["source"]].append(record)
    chosen = defaultdict(set)
    def cost_key(r):
        return (r["maximum_source_sse"],r["pair_sse"],r["cell"],r["unique_index"])
    for sid, records in groups.items():
        best = min(records,key=cost_key)
        smallest = min(records,key=lambda r:(r["response_active_count"],*cost_key(r)))
        chosen[best["unique_index"]].add("minimum_source_cost")
        chosen[smallest["unique_index"]].add("minimum_positive_support")
        for support in sorted({r["response_active_count"] for r in records}):
            best_for_support = min([r for r in records if r["response_active_count"]==support],key=cost_key)
            chosen[best_for_support["unique_index"]].add(f"minimum_cost_at_support_{support}")
    rank_records = []
    for index in sorted(chosen):
        result = cubic_certificate(engine, unique[index], *pixels[index],pairing_candidates[index])
        result.update(unique_index=index,selection_roles=sorted(chosen[index]),
                      source_sse=unique[index]["source_sse"],pair_sse=unique[index]["pair_sse"])
        rank_records.append(result)
    positive_sources = sorted(groups)
    if complete:
        require(positive_sources == sorted(map(int,final["extension_added_sources"])),
                "Positive archive coverage differs from final extension coverage")
    small_sources = sorted({r["source"] for r in unique if r["response_active_count"]==6})
    result = dict(bank=bank,completed_run=complete,
        final_denominator=len(engine.sources) if complete else None,
        final_baseline_successes=final["baseline_successes"] if complete else None,
        final_extension_attempted=len(final["extension_attempted_sources"]) if complete else None,
        final_extension_added=final["extension_added_count"] if complete else None,
        completed_extension_source_archives=len(archives),archive_rows=len(references),
        unique_ordered_pairs=len(unique),duplicate_archive_rows=len(references)-len(unique),
        audited_positive_sources=positive_sources,six_site_positive_sources=small_sources,
        sources_added_by_larger_support_in_saved_union=sorted(set(positive_sources)-set(small_sources)),
        all_checks_pass=True,archives_unchanged=True,source_cap=SOURCE_CAP,pair_cap=PAIR_CAP,
        uncertainty_radius="1/1000 on the 179 non-target model coordinates",
        strict_uniform_margin="greater than 1/100000000",
        no_new_construction_or_model_change=True,
        freeze_sha256=sha256_file(freeze_path),frozen_files_checked=frozen_checked+2,
        model_provenance=engine.provenance["input_sha256"],
        archive_info=archive_info,archive_row_references=references,unique_pair_checks=unique,
        selected_cubic_certificates=rank_records,
        limitations=["Incomplete-run counts have no final success-rate interpretation.",
            "Duplicate rows are retained in the audit mapping but exact pair checks are cached.",
            "A failed one-dimensional modular rank test does not prove reducibility. A separately validated complete structured kernel may support an exact binary-subset certificate; otherwise the result stays inconclusive.",
            "Endpoint irreducibility does not establish support minimality, globally minimum source cost, or impossibility of pair paths with changing common moments.",
            "Six-site support counts interbranch response differences; common context edits may alter additional source patches."],
        wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
        audit_code_sha256=sha256_file(Path(__file__)))
    result["structured_certificate_code_sha256"]=sha256_file(OUT/"structured_trade_certificate.py")
    output = OUT / f"{bank}_extension_audit.json"
    output.write_text(json.dumps(result,indent=2)+"\n")
    return result


def render(results):
    lines=["# Independent audit of fresh extension positives","",
        "Read-only replay of saved native witnesses. No constructor, optimizer, model or frozen protocol was modified.","",
        "## Exact checks","",
        "Every archive row is mapped to a checked pixel pair. Ordered pixel duplicates share an exact replay. The audit recomputes all complete raw response tensors through degree three in every cell, deployed codes, exact source and pair SSE, and all-rival affine robustness with Python-integer arithmetic. It also compares these results with the frozen independent verifier.","",
        "| Bank | Run complete | Archive rows | Unique pairs | Positive sources audited | Final denominator |",
        "|---|---|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['bank']} | {r['completed_run']} | {r['archive_rows']} | {r['unique_ordered_pairs']} | {len(r['audited_positive_sources'])} | {r['final_denominator'] if r['completed_run'] else 'pending'} |")
    lines += ["","Counts for incomplete runs are interim audit counts and must not be used as final coverage rates.","",
        "## Selected irreducibility certificates","",
        "Selection is predetermined: minimum source cost per source, minimum positive support per source, and minimum source cost at each observed positive support size. All are already saved witnesses; this audit generates no new candidate.","",
        "| Bank | Source/cell | Contrast sites | Affine rank | Max source SSE | Cubic rank / simple threshold | Active trade | Common-response extension |",
        "|---|---|---:|---:|---:|---|---|---|"]
    for r in results:
        for c in r["selected_cubic_certificates"]:
            n=c["response_active_count"]
            extension=c["common_response_extension_certificate"]["status"]
            lines.append(f"| {r['bank']} | {c['source']}/{c['cell']} | {n} | {c['active_response_affine_rank']} | {max(c['source_sse'])} | {c['homogeneous_cubic_rank_certificate']['rank']}/{2*n-1} | {c['status']} | {extension} |")
    lines += ["","A nonzero minor modulo 1 000 003 together with the exact full sign relation certifies rational rank 2n−1 when that threshold is reached. The unique relation then rules out every proper balanced subset, without requiring a prior matching of occurrences and without changing their original branch membership.","",
        "For larger common-centre families, a lower rank need not mean reducibility. A separate exact audit validates the actual antipodal geometry, computes the rational rank r of the signed-axis matrix R, and tests whether the cubic rank reaches its structural upper bound3m+r. Equality identifies the entire moment kernel. Only then can complete enumeration of all proper binary subsets certify irreducibility beyond the one-dimensional-kernel criterion. A discovered proper binary relation is replayed as a subcollision; any failed hypothesis leaves the status inconclusive.","",
        "The common-response extension checks one column per distinct response shared by both branches in the complete target cell. If these columns each increase the active rank, no branch-preserving selection of common occurrences can split the active contrast into smaller balanced components. The complete pair still contains trivial common components. Failure of this sufficient increment test is inconclusive, and never a claim that a splitting exists.","",
        "## Interpretation limits","",
        "Irreducibility concerns a realized response trade. It does not show that the source needs that many sites, that the cost is globally minimal, or that a sequence of joint pair edits with changing common moments is impossible. The contrast-site count excludes common edits; their pixel costs are checked and reported separately. The analytic panel is a predetermined subset of the original-bank panel, not an additional independent sample.",""]
    (OUT/"independent_fresh_extension_audit.md").write_text("\n".join(lines))


def self_test():
    start=time.perf_counter()
    engine=verifier_module().NativePairEvaluator(panel=BASE/"data/S7/inputs/panel.npz",
        model_dir=BASE/"data/S4/results/native",heads=("affine",),
        panel_role="existing_development_selftest_only",source_cap=SOURCE_CAP,pair_cap=PAIR_CAP)
    cases=[(BASE/"phase5/pgd_tuning20/t0.0025_s0.25/witnesses.npz",5,573,0,4,7),
           (HERE/"global_budget40000_source651/frontiers.npz",151,651,2,12,23)]
    checks=[]
    for path,row,sid,cell,n,rank in cases:
        with np.load(path,allow_pickle=False) as z:a,b=z["a"][row].copy(),z["b"][row].copy()
        record=audit_pair(engine,sid,cell,a,b)
        cubic=cubic_certificate(engine,record,a,b)
        require(record["response_active_count"]==n and cubic["homogeneous_cubic_rank_certificate"]["rank"]==rank,
                "Existing witness self-test changed")
        failures=[]
        for name,aa,bb,cc in [("wrong_declared_target",a,b,(cell+1)%4),
                              ("identical_branches",a,a,cell)]:
            try:audit_pair(engine,sid,cc,aa,bb)
            except AuditFailure as error:failures.append(dict(test=name,rejected=True,reason=str(error)))
            else:raise AuditFailure(f"Negative self-test accepted: {name}")
        damaged=a.copy();damaged[0,0,0]=int(damaged[0,0,0])+(-1 if damaged[0,0,0]==255 else 1)
        try:audit_pair(engine,sid,cell,damaged,b)
        except AuditFailure as error:failures.append(dict(test="one_pixel_corruption",rejected=True,reason=str(error)))
        else:raise AuditFailure("Single-pixel corruption was accepted")
        checks.append(dict(source=sid,known_positive_passed=True,cubic_rank=rank,negative_controls=failures))
    report=dict(self_test_passed=True,fresh_data_used=False,checks=checks,
                wall_seconds=time.perf_counter()-start,code_sha256=sha256_file(Path(__file__)))
    (OUT/"self_test.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank",choices=("original","analytic","all"),default="all")
    parser.add_argument("--require-complete",action="store_true")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(),indent=2));return
    banks=list(BANKS) if args.bank=="all" else [args.bank]
    results=[audit_bank(bank,args.require_complete) for bank in banks]
    render(results)
    for r in results:
        print(json.dumps({k:r[k] for k in ("bank","completed_run","archive_rows","unique_ordered_pairs",
             "audited_positive_sources","all_checks_pass","wall_seconds")}))


if __name__=="__main__":
    main()
