# Certifying unit-weight irreducibility with a larger rational moment kernel

This is an audit of already constructed response trades. It is not a new image constructor, a new lattice algorithm or a new general tensor theorem. The proof was independently checked by the literature agent before adoption. None of the frozen search dependencies is changed.

## The exact family being checked

Let the audited target-cell occurrences be

\[
A_i^\pm=p\pm(z_i+a_iw),\qquad
B_i^\pm=p\pm(z_i-a_iw),\qquad i=1,\ldots,m,
\]

where w≠0, a_i∈{−1,1}, and Σ_i a_i z_i=0. All the equations are checked against the actual saved responses, using the proposed pairing only to label occurrences. The target cell contains n=2m differing occurrences per branch. Other pointwise common responses have been cancelled. The pairing must cover every remaining occurrence exactly once, and all pairs must share the same centre p in both branches.

Let F be the matrix whose columns are every monomial of degrees0,…,3 evaluated at the4m occurrences, with A columns followed by B columns. These are **unsigned columns**. Let R=[a_1z_1,…,a_mz_m] and let r=rank_Q R. Define the injective map Φ by placing (t_i,t_i) on the two A occurrences of pair i and (−t_i,−t_i) on its two B occurrences.

## Proposition: complete kernel from a matching rank bound

\[
\Phi(\ker_{\mathbb Q}R)\subseteq\ker_{\mathbb Q}F,
\qquad \operatorname{rank}_{\mathbb Q}F\le3m+r.
\tag{1}
\]

If a modular nonzero minor certifies rank F≥3m+r, then

\[
\boxed{\ker_{\mathbb Q}F=\Phi(\ker_{\mathbb Q}R).}
\tag{2}
\]

**Proof.** Translation by p is an invertible change of basis among monomials through degree3, so centre at zero. For coefficients Φ(t), the degree0, degree1 and degree3 terms cancel pairwise. The degree2 tensor is

\[
8\operatorname{sym}\!\left(w\otimes\sum_i t_i a_i z_i\right).
\]

It vanishes whenever Rt=0. Since Φ is injective, its image has dimension m−r, so the4m-column matrix F has rank at most4m−(m−r)=3m+r. A nonzero minor modulo a prime certifies a nonzero integer/rational minor, supplying the reverse rank inequality. The two nested nullspaces then have the same dimension, which proves (2). □

The rank r of R must be its **exact rational rank**. Substituting only a modular lower estimate for r could falsely claim equal nullspace dimensions. The implementation uses exact FLINT rational rank for R and replays the reported modular minor of F. It does not merely compare two modular ranks.

## Corollary: arbitrary subcollisions reduce exactly to binary subsets

Under (2), a proper nonempty balanced subcollision exists if and only if

\[
\exists\,\varnothing\ne I\subsetneq\{1,\ldots,m\}
\quad\text{such that}\quad\sum_{i\in I}a_i z_i=0.
\tag{3}
\]

**Proof.** An arbitrary subcollision, including arbitrary reassignment between response occurrences, has a coefficient vector c with entries0 or1 on A columns and0 or−1 on B columns. Its complete moment equality is precisely Fc=0. Equation(2) forces c=Φ(t). Each A coordinate then forces t_i∈{0,1}; it also forces the two A and two B occurrences of pair i to be selected together. This paired selection is a **consequence of the full kernel equality**, not a restriction imposed on which subcollisions are considered. Thus c is a proper subcollision exactly when the binary vector t is neither zero nor one and Rt=0. Conversely, every such t directly supplies a balanced subcollision. □

This distinguishes rational dependencies from unit-weight reducibility. A multidimensional rational kernel may have only the zero and all-one binary vectors. The usual one-dimensional-kernel criterion would then be inconclusive, while (2)–(3) proves irreducibility of the empirical trade.

## Finite exact replay and failure states

For at most16 pairs, direct exact enumeration is small. Since R1=0, every proper zero subset has a proper zero complement. It is enough to enumerate all nonempty subsets excluding the final pair: at most2^15−1=32,767 masks. The sums use Python integers. Finding a zero mask gives a replayed proper subcollision; exhausting the domain without one proves irreducibility, conditional on the verified full-kernel equality.

The implementation returns an inconclusive status if the geometric family, the integral-axis implementation condition, the matching rank bound or the declared enumeration limit fails. A smaller modular rank alone is not evidence of reducibility. It reports `CERTIFIED_REDUCIBLE` only when an actual proper binary subcollision has also been checked in the complete monomial matrix.

For q=8, the earlier rank test becomes structurally inadequate when m>q+1. Indeed, r≤q implies rank F≤3m+q<4m−1. For m=12 and16 this gives upper ranks44 and56, respectively, instead of the one-dimensional-kernel thresholds47 and63. Reaching44 or56 can still suffice for the complete characterization above.

## Falsifiable controls

`structured_trade_certificate.py` contains two fixed examples with m=6, q=4, r=4 and rank F=22<23. One has a rational nullspace of dimension2 but no proper binary relation and is certified irreducible. The other has a proper zero subset of three pairs and is certified reducible. The control also rejects a corrupted modular minor and leaves a weakened rank certificate or corrupted geometry inconclusive. The examples require no image, classifier, new validation query or optimizer.

A certificate concerns the realized trade after cancellation of pointwise common responses. It establishes neither support minimality among all successful source edits nor a globally minimal pixel cost. It also does not obstruct paths of pairs whose common moment values change during construction.

## Reintroducing the common responses of the complete target cell

Irreducibility after cancelling common occurrences does not by itself preclude an alternative decomposition that uses those occurrences as intermediates. The audit therefore adds a sufficient check on the actual complete target cell.

Let G contain one monomial column for each distinct response common to A and B at pointwise equal sites. Repetitions are recorded separately. If

\[
\operatorname{rank}[F,G]=\operatorname{rank}F+\#\operatorname{columns}(G),
\]

then the common columns are independent modulo the active column span. For any balanced subcollision of the complete pair, let c be its signed active-occurrence coefficients and α its net signed multiplicity of each common response. The relation Fc+Gα=0 forces α=0 and Fc=0. If the active trade is certified irreducible, c selects either all active occurrences in both branches or none. Thus common occurrences cannot fragment its nontrivial contrast into smaller balanced trades, even with arbitrary reassignment.

This does not call the complete pair irreducible: it still contains trivial equal-response components. It proves that any component involving its nontrivial contrast contains all the active occurrences. The check uses the exact active rank already certified by either method, and a nonzero modular minor of the augmented matrix reaching the displayed upper bound. A failed rank increment remains inconclusive; it is not evidence that such a decomposition exists.
