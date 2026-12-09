"""Exact irreducibility audit for a validated common-centre response family.

This file constructs no images. It identifies the entire rational moment
kernel from a geometric inclusion and a matching rank certificate, then tests
all binary subrelations. A larger rational kernel alone is not reducibility.

SCOPE CLARIFICATION: a subcollision selects occurrences from the original
A and B branches. Their branch membership never changes: its coefficients
in the unsigned moment matrix are 0 or +1 on A and 0 or -1 on B. No prior
matching of selected occurrences is required. The full-kernel equality
forces paired binary selection; it does not certify ternary relations
that would allow an occurrence to move to the opposite branch.
The historical key arbitrary_occurrence_reassignment_covered is retained
for compatibility and denotes only this branch-preserving scope.
"""
from __future__ import annotations

from itertools import combinations_with_replacement
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from flint import fmpz_mat

HERE=Path(__file__).resolve().parent
PRIME=1_000_003


def moment_frame(points):
    points=np.asarray(points,dtype=object)
    return np.asarray([np.prod(points[:,ix],axis=1) if ix else np.ones(len(points),dtype=object)
        for degree in range(4)
        for ix in combinations_with_replacement(range(points.shape[1]),degree)],dtype=object)


def rational_rank(matrix):
    return int(fmpz_mat(np.asarray(matrix,dtype=object).tolist()).rank())


def binary_subset_test(columns,max_pairs=16):
    """Exhaustive exact binary sums, using complement symmetry.

    In certify(), the columns are the signed response axes R. A binary
    mask selects complete pairs under Phi with their original A/B signs.
    This routine does not enumerate ternary coefficients or branch flips.
    """
    columns=np.asarray(columns,dtype=object)
    q,m=columns.shape
    if not 1<=m<=max_pairs:
        return dict(status="INCONCLUSIVE_ENUMERATION_LIMIT",pairs=m)
    if any(int(x) for x in columns.sum(1)):
        raise ValueError("The complete binary relation is not zero")
    # Every proper nonempty zero subset has a nonempty proper zero complement.
    # Exactly one of the two excludes the final index. Enumerating all nonempty
    # subsets of indices0..m-2 is therefore complete for irreducibility.
    sums=[tuple(0 for _ in range(q))]
    last=1<<(m-1)
    for mask in range(1,last):
        bit=mask&-mask;index=bit.bit_length()-1
        previous=sums[mask^bit]
        total=tuple(previous[j]+int(columns[j,index]) for j in range(q))
        sums.append(total)
        if not any(total):
            subset=[i for i in range(m-1) if mask>>i&1]
            return dict(status="PROPER_BINARY_RELATION_FOUND",pairs=m,
                        masks_examined=mask,complete=False,proper_zero_subset=subset,
                        subset_mask=mask,subset_sum=list(total),
                        exhaustive_domain_if_no_witness=last-1)
    return dict(status="NO_PROPER_BINARY_RELATION",pairs=m,
                masks_examined=last-1,complete=True,proper_zero_subset=None,
                exhaustive_domain_if_no_witness=last-1)


def certify(a,b,pairs,rank_certificate,max_pairs=16):
    """Return a certificate or an explicit inconclusive status.

    a,b are the actual audited response occurrences after pointwise common
    occurrences have been removed. pairs indexes these rows, not pixel sites.
    The rank certificate belongs to moment_frame(concatenate((a,b))). Its
    nonzero minor is independently verified here before an irreducibility
    conclusion. R's rank is computed exactly over Q with FLINT.

    The arrays a and b retain their original branch identities. For a
    subcollision, A rows can only have coefficients 0 or +1 and B rows
    only 0 or -1. The pairing is used to establish the full kernel; it
    is not an assumed restriction on subcollisions before that proof.
    """
    a,b=np.asarray(a,dtype=object),np.asarray(b,dtype=object)
    pairs=np.asarray(pairs,dtype=np.int64)
    result=dict(method="common-centre kernel characterization plus exact binary subsets",
                status="INCONCLUSIVE_GEOMETRY",irreducible_certified=False,reducible_certified=False)
    if a.ndim!=2 or b.shape!=a.shape or pairs.ndim!=2 or pairs.shape[1]!=2:
        result["reason"]="Invalid response or pairing shape";return result
    n,q=a.shape;m=len(pairs)
    if n!=2*m or sorted(pairs.ravel().tolist())!=list(range(n)):
        result["reason"]="Pairing does not partition exactly the audited occurrences";return result
    centre_sums=a[pairs[:,0]]+a[pairs[:,1]]
    if not np.all(centre_sums==centre_sums[0]) or not np.all(b[pairs[:,0]]+b[pairs[:,1]]==centre_sums[0]):
        result["reason"]="The actual A/B occurrences do not share one antipodal centre";return result
    a_diff=a[pairs[:,0]]-a[pairs[:,1]]
    b_diff=b[pairs[:,0]]-b[pairs[:,1]]
    axes4=a_diff+b_diff;steps4=a_diff-b_diff
    if np.any(axes4%4) or np.any(steps4%4):
        result["reason"]="This audit implementation requires integral axes and steps";return result
    axes,steps=axes4//4,steps4//4
    w=steps[0]
    if not np.any(w):
        result["reason"]="Zero common contrast direction";return result
    signs=[]
    for step in steps:
        if np.array_equal(step,w):signs.append(1)
        elif np.array_equal(step,-w):signs.append(-1)
        else:
            result["reason"]="Actual pair steps are not plus/minus one common direction";return result
    R=axes.T*np.asarray(signs,dtype=object)[None,:]
    if np.any(R.sum(1)):
        result["reason"]="Full signed-axis relation does not vanish";return result
    r=rational_rank(R)
    upper=3*m+r
    result.update(pairs=m,response_dimension=q,local_pairing=pairs.tolist(),
        twice_common_centre=centre_sums[0].tolist(),axes=axes.tolist(),
        signed_common_steps=signs,common_step=w.tolist(),R=R.tolist(),
        rational_rank_R=r,known_kernel_dimension=m-r,
        structural_upper_rank_F=upper,verified_common_centre_geometry=True,
        rank_R_arithmetic="Exact FLINT rational rank; not a modular lower estimate")
    observed=int(rank_certificate["rank"])
    if observed>upper:
        raise ValueError("Rank certificate contradicts the proved geometric kernel inclusion")
    if observed<upper:
        result.update(status="INCONCLUSIVE_RANK",reason="Certified rank does not reach the structural upper bound")
        return result
    if int(rank_certificate["prime"])!=PRIME:
        raise ValueError("Unexpected rank-certificate prime")
    rows=rank_certificate["pivot_rows"];columns=rank_certificate["pivot_columns"]
    if len(rows)!=upper or len(columns)!=upper:
        raise ValueError("Rank certificate has the wrong minor size")
    # Unsigned columns remain ordered A then B. The next check supplies
    # their fixed branch signs; no occurrence is transferred or relabelled.
    F=moment_frame(np.concatenate((a,b)))
    if np.any(F@np.asarray([1]*n+[-1]*n,dtype=object)):
        raise ValueError("Exact full signed moment relation failed")
    minor=F[np.ix_(rows,columns)]%PRIME
    determinant=int(fmpz_mat(minor.tolist()).det()%PRIME)
    if determinant==0 or determinant!=int(rank_certificate["nonzero_minor_determinant_mod"]):
        raise ValueError("Nonzero modular minor could not be replayed")
    result.update(exact_rank_F=upper,rational_kernel_completely_characterized=True,
        rank_minor_replayed=True,rank_minor_determinant_mod=determinant,
        kernel_formula="ker_Q F = Phi(ker_Q R); Phi repeats t_i twice on A and -t_i twice on B")
    subsets=binary_subset_test(R,max_pairs)
    result["binary_subset_certificate"]=subsets
    # Legacy output-key wording below means arbitrary selection WITHIN
    # the original branches, not reassignment from A to B or vice versa.
    if subsets["status"]=="NO_PROPER_BINARY_RELATION":
        result.update(status="CERTIFIED_IRREDUCIBLE",irreducible_certified=True,
            arbitrary_occurrence_reassignment_covered=True)
    elif subsets["status"]=="PROPER_BINARY_RELATION_FOUND":
        selected=subsets["proper_zero_subset"]
        selected_rows=pairs[selected].ravel().tolist()
        # Positive contributions come from A and negative ones from B,
        # exactly as in the original branch-preserving subcollision.
        require_residual=moment_frame(a[selected_rows]).sum(1)-moment_frame(b[selected_rows]).sum(1)
        if np.any(require_residual):raise ValueError("Proposed binary subcollision failed exact replay")
        result.update(status="CERTIFIED_REDUCIBLE",reducible_certified=True,
            proper_balanced_subcollision_a_occurrences=selected_rows,
            proper_balanced_subcollision_b_occurrences=selected_rows,
            proper_subcollision_moments_exact=True)
    else:
        result.update(status="INCONCLUSIVE_ENUMERATION_LIMIT")
    return result


def self_test():
    sys.path.insert(0,str(HERE))
    from audit_new_extension_positives import modular_rank_certificate
    examples=[
        ("irreducible_with_rational_nullity2",np.array([[2,-1,1,0],[1,2,-2,1],[-1,0,2,2],
            [0,1,1,-2],[2,2,0,1],[-4,-4,-2,-2]],dtype=object),np.array([1,2,-1,1],dtype=object),True),
        ("reducible_two_balanced_triads",np.array([[2,1,0,0],[1,-1,0,0],[-3,0,0,0],
            [0,0,1,2],[0,0,2,-1],[0,0,-3,-1]],dtype=object),np.array([1,2,3,4],dtype=object),False)]
    records=[]
    for name,U,w,expected in examples:
        a=np.stack((U+w,-U-w),1).reshape(-1,4)
        b=np.stack((U-w,-U+w),1).reshape(-1,4)
        pairing=np.arange(len(a)).reshape(-1,2)
        rank=modular_rank_certificate(moment_frame(np.concatenate((a,b))))
        result=certify(a,b,pairing,rank)
        assert rank["rank"]==22<2*len(a)-1
        assert result["rational_rank_R"]==4 and result["known_kernel_dimension"]==2
        assert result["irreducible_certified"]==expected
        assert result["reducible_certified"]==(not expected)
        weak=dict(rank,rank=21)
        assert certify(a,b,pairing,weak)["status"]=="INCONCLUSIVE_RANK"
        corrupt=dict(rank,nonzero_minor_determinant_mod=0)
        try:certify(a,b,pairing,corrupt)
        except ValueError:pass
        else:raise AssertionError("Invalid modular minor was accepted")
        damaged=a.copy();damaged[0,0]+=1
        assert certify(damaged,b,pairing,rank)["status"]=="INCONCLUSIVE_GEOMETRY"
        records.append(dict(name=name,rank_certificate=rank,structured_certificate=result,
                            weak_rank_inconclusive=True,corrupt_minor_rejected=True,corrupt_geometry_inconclusive=True))
    report=dict(all_tests_pass=True,no_images_or_models_loaded=True,tests=records,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/"structured_trade_self_test.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    r=self_test();print(json.dumps({"all_tests_pass":r["all_tests_pass"],"cases":len(r["tests"])}))
