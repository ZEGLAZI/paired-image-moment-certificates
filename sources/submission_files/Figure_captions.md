# Figure captions

Current wording and numbering from the compiled manuscript and supplement.

## Figure 1

Native variants of CIFAR-10 test image 6109. The box marks the target $16\times16$ cell. Each branch changes 36 pixel positions from the source; four differ between branches. The difference panel gives the largest absolute RGB-channel difference in native codes. Pair PSNR is 45.76 dB; source PSNR is at least 40.03 dB. The displayed statistic values concern the overlapping-window head. The disjoint and overlapping affine heads certify bird for A and deer for B over their prescribed common input domains. The pair realizes a decision-changing fourth-order contrast in encoded images while keeping all other inputs of the displayed classifier identical.

## Figure 2

Coupled native construction. Projection minimizes worst branch distortion for the fixed family of Proposition 2. Family selection, integer pursuit and common completion use finite search budgets. Re-extraction checks encoded equalities, costs and margins. Exclusions concern fixed families; an exhausted search remains unresolved. Exact quartet placement (Section 4.4) is a separate branch.

## Figure 3

Frozen confirmation and observed support costs. The two 20-image bars use the same predefined subset of the primary 50, with the original and analytic chains. The cost panel shows the worse branch-to-source pixel SSE. A missing six-site point means no such positive was found in the declared portfolio. Larger supports improve some costs, not every source; all added sources have a six- or eight-site witness.

## Figure 4

Three consequences of native realization, from archived pixels and predictions. (a) A statistical contrast without class change. (b) A four-site ship/cat witness on source 573, outside its excluded source-centred adjacent-pair family. (c) On 651, identical common edits cost 5,041 SSE per branch, preserve every A-minus-B pixel and turn equal winners into certified truck/airplane decisions. The difference maps use their labelled native-code scales. Complete moments through degree three and 179 non-target codes agree within each final pair.

## Figure S1

Two native 8-bit variants of CIFAR-10 test image 6109. The box encloses the target $16\times16$ cell. Each variant differs from the source at 36 pixel positions. Only four positions differ between A and B. The right panel gives the largest absolute RGB-channel difference at each pixel in native codes. The PSNR is 45.76 dB between variants and at least 40.03 dB from either variant to the source. The affine classifiers trained with overlapping and disjoint windows both predict bird for A and deer for B throughout the prescribed range of the remaining inputs.

## Figure S2

Constructed separation with the original integer bank. The coupled pair preserves complete moments through degree three at source cost 32 per branch. Exact checks exclude every nontrivial balanced component of at most five occurrences per branch at whole-branch budget 50. This is a constructed source and a statistical separation; both branches predict class one.

## Figure S3

Verified native photographs and variants. Labels above A/B are model predictions, not human annotations of the variants. The rectangle indicates the target cell. Source 651 has 12 contrast patches but 252 patches edited from the source in each branch, including 240 common patches. Its full costs, including the common context, appear in Table 4.

## Figure S4

Two renderings of CIFAR-10.1 v6 source 1, the first source by index in its panel with exact degree four for ResNet-20. Both renderings belong to the 36-image witness that excludes cubic scores. Quartic scores reproduce all 649 decisions on the full grid. The difference map shows the largest absolute RGB-channel change at each pixel.

## Figure S5

Five variants of CIFAR-10.1 image 1292, whose source annotation is frog. Each column gives the edit coordinate, the rendered image, CifarNet's predicted class and the dog score minus the cat score. The four sign changes along this line exclude cubic scores.

## Figure S6

Drexel Cloth3 at $60^\circ$. Panels A and B show corresponding crops from the two stored RGB images. Panel C gives their signed red-channel difference (A minus B) in grey-level equivalents on a 0--255 scale. For panel D, we applied the reference CPU extractor to both full $224\times224$ images. For each winner, the bars give the smallest observed margin and the smallest uniform lower bound across the 19 rivals, in units of $10^{-4}$. Source exposures are from \citet{drexel}.

## Figure S7

KTH cotton specimen b under two lights. Along each curve, the finest-scale $2\times2$ shape stays fixed at the value measured under the indicated light. The remaining features follow the line segment joining their values in the two photographs. Each curve gives the corresponding winner's margin over its strongest rival. Both margins stay positive. The interval calculation also covers perturbations off the segment at the prescribed radii.

## Figure S8

CPU time saved on the same 95 recorded Drexel images. Positive values favour the second method named in each comparison. For each image we took the median of five interleaved paired rounds. Points give mean material-level differences. The intervals were obtained by resampling the 19 materials. The same-order comparison changes only the bound. All values come from the archived timings.

