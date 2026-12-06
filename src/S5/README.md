# S5 · Decision degree and fidelity

S5 v1.0 supplies the measured controls, class decisions and integer proofs for Theorem 2 and the ResNet experiments. These commands start from the repository root after unpacking the six journal supplements as described in the [main README](../../README.md).

## Verify the archived results

~~~sh
python src/S5/verify_degree.py evidence/S5/results
python src/S5/measures.py evidence/S5/results
python src/S5/check_surrogate.py evidence/S5/results
python src/S5/check_norb.py evidence/S4/results evidence/S5/results
~~~

The first command checks the 890-node proof in `cubic_fidelity_proof.json`, all 36-image tests and the dense-grid witnesses using integer arithmetic. The dense-grid source lists under `results/dense` distinguish unscreened sources, cubic fits and cases requiring higher degree. The held-out comparison uses separate controls in `results/surrogate`.

## Reproduce the models and edit grids

~~~sh
python -m pip install -r src/S5/requirements.txt
python src/S5/get_inputs.py inputs
python src/S5/reproduce_s5.py evidence/S4 inputs reproduced/S5
python src/S5/plot_case.py inputs reproduced/S5 Figure_2.pdf
~~~

Input preparation checks the identities of the CIFAR-10 test batch, CIFAR-10.1 v6 and the two public ResNet checkpoints. An existing official CIFAR-10 archive can be supplied with `--cifar-archive`. Full reruns depend on the inference and optimization libraries. Different integer witnesses can establish the same lower bound. The scientific comparisons use verified decisions, attained degree and per-source status. Panel definitions, edit rules and original execution records are in the supplementary ZIP.
