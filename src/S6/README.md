# S6 · Decision audit and compact cubic exclusions

S6 v1.0 contains the CifarNet measurements and the compact proofs for CifarNet, ResNet-20 and ResNet-56. Use the [main README](../../README.md) to extract S4, S5 and S6. Run from the repository root.

## Verify stored decisions

~~~sh
python src/S6/verify_audit.py src/S5 evidence/S6/results
python reproduce/check_audit_bootstrap.py evidence/S6/results
python src/S6/analyze_audit.py evidence/S6/results
python src/S6/verify_proofs.py evidence/S6/results/compact_proofs.json
~~~

The two `summary.csv` files, one under `evidence/S6/results/external` and one under `confirmation`, list all candidate sources. Every eligible source has a matching NPZ. Its `held`, `actual`, `label_prediction` and `logit_prediction` arrays pair previously unused four-dimensional controls with the network's observed winners and the two fitted cubic predictions. The grid logits and fourfold validation predictions are stored separately in that file.

`analyze_audit.py` regenerates `audit_summary.json` in the extracted working directory. To compare with the original summary, run `check_audit_bootstrap.py` first on a freshly extracted copy. It independently counts errors, reselects 40 or 20 photographs per draw, and verifies all paired percentile intervals. Each draw uses the same resampled photographs for every ranking rule.

## Re-query the compact supports from RGB

~~~sh
python -m pip install -r src/S5/requirements.txt
python src/S5/get_inputs.py inputs
python src/S6/verify_proofs.py evidence/S6/results/compact_proofs.json --run-models --s5 src/S5 --inputs inputs --model-dir inputs --report compact_replay.json
~~~

The inference check regenerates each support image, evaluates the released networks in binary32 and binary64 and checks every recorded winner. The model loader validates the CifarNet checkpoint digest. The support sets measure the cost of checking an already discovered cubic exclusion. Quartic fits and discovery use the full grids.

## Recompute the full CifarNet audit

~~~sh
python src/S6/reproduce_audit.py evidence/S4 evidence/S5 inputs inputs reproduced/S6 validation
python src/S6/reproduce_audit.py evidence/S4 evidence/S5 inputs inputs reproduced/S6 external
python src/S6/reproduce_audit.py evidence/S4 evidence/S5 inputs inputs reproduced/S6 confirmation
python src/S6/verify_audit.py src/S5 reproduced/S6
python src/S6/analyze_audit.py reproduced/S6
python src/S6/compact_proofs.py evidence/S5 reproduced/S6 inputs reproduced/S6/compact_proofs.json
python src/S6/plot_five.py src/S5 inputs reproduced/S6 Figure_3.pdf
~~~

The CifarNet release details, original image and model sources, selection protocol and per-source measurements are documented in the supplementary archive.
