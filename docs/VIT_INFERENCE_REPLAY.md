# Fresh ViT inference from the frozen GPU study

This procedure restores the executable GPU collector, its public scientific inputs and the 400 selected ImageNetV2 image files. It can start a **new** execution of the pretrained teacher. Scientific code, configurations, sampling plans and image bytes remain unchanged. Six administrative files from the historical freeze are omitted from the public package; a derived public execution profile identifies those omissions explicitly. The recorded verification covers saved traces and collector preparation. A fresh teacher run is a separate operation.

For the paper's existing tables and saved label/interface checks, use [REPRODUCING.md](REPRODUCING.md). Those checks do not require this expensive inference step. Run all commands below from the repository root, using separate new directories for preparation and results.

## 1. Download the four input archives

The original GPU execution freeze binds files distributed across the protocol package and the two GPU evidence packages. Public copies exclude administrative correspondence and delivery records. The selected pixels are in a fourth archive:

```sh
python reproduce/download_pr_artifacts.py --output archives \
  --only imagenet400_code --only imagenet400_pixels \
  --only vit_journals --only vit_audit
```

The [artifact manifest](../data/pr/manifest.json) pins each complete ZIP and its byte parts. The preparer independently verifies the full archive hashes before reading their members.

| Archive identifier | Contribution to the restored study |
| --- | --- |
| `imagenet400_code` | Frozen study protocol, selection, sampling plans, methods and supporting code/provenance. |
| `imagenet400_pixels` | All 400 selected source image files, checked against the GPU freeze. |
| `vit_journals` | Original `freeze_gpu.json`, the GPU `model_backend.py` and GPU `execution_config.json`. |
| `vit_audit` | The recovered GPU collector whose bytes match the original execution freeze. |

The file names containing `IJCV` are historical archive names. The current manuscript and supplementary numbering are recorded in [PR_TABLE_MAP.md](../reproduce/PR_TABLE_MAP.md).

## 2. Restore and validate the public scientific profile without inference

Use Python 3.12. The preparer uses only the standard library. The collector's `--help` and `validate` commands also need the non-neural dependencies installed by `reproduce/requirements-pr.txt`:

```sh
python -m pip install -r reproduce/requirements-pr.txt
python reproduce/prepare_vit_inference.py \
  --archives archives --output work/vit_gpu_v2_check
python work/vit_gpu_v2_check/collect_stage8.py --help
python work/vit_gpu_v2_check/collect_stage8.py validate \
  --study-root work/vit_gpu_v2_check \
  --freeze work/vit_gpu_v2_check/freeze_gpu_public.json
```

The destination must not exist. The preparer checks **319 retained scientific dependency files and 400 source image files**, retaining their original relative paths. It writes `INFERENCE_PREPARATION.json` with the archive and member digests, the six omitted administrative members and the new profile's hash. It makes no image-decoding or neural calls. The unchanged collector's `validate` command then checks the public profile's protocol, selection, sampling plans and execution bindings; its expected status is `PASS_FROZEN_INPUTS_ONLY`.

The historical `freeze_gpu.json` is copied unchanged as provenance. Its original 325-file closure is **not** claimed for the public package. `freeze_gpu_public.json` is an explicitly dated derivative created after the original collection. It retains all 400 image bindings, the checkpoint binding and the hashes of all retained scientific files. The protocol archive's `PUBLIC_CURATION.json` and the generated profile identify the six exclusions by path, digest and reason: editorial assessments, internal review records and delivery receipts. No missing file is fabricated or replaced by a placeholder.

The [public preparation receipt](../reproduce/verified_runs/2026-12-09/vit_inference_preparation.json) records a successful assembly from the final public ZIPs, collector help/import checks and `validate`, with all six omitted files absent. No checkpoint was loaded, no source image was decoded, and no new neural call was made.

The collector already accepts an alternative `--freeze` path, so no numerical or execution-code patch is needed. Its required historical status string is preserved in the public profile solely for compatibility; the profile explains that this string describes the original freeze, not a new claim of registration before inference. Use `freeze_gpu_public.json` for execution. The original full freeze intentionally cannot validate an incomplete administrative archive.

Exactly three GPU files differ from the earlier CPU protocol package. The helper restores their original GPU bytes from the evidence archives and verifies the hashes bound by the historical GPU freeze:

| Restored path | Source member | SHA-256 |
| --- | --- | --- |
| `collect_stage8.py` | `vit_audit`: `ijcv_reprise/stage8_natural_context_audit/postprocessing/kaggle_gpu_v2/conformity/collect_stage8_gpu_reconstructed.py` | `d0e53d76c7eb4d38de1612e236baccd9a0dfa1eb79e75d05068f8e27dfe0683e` |
| `model_backend.py` | `vit_journals`: `model_backend.py` | `fceebacb927fa22a279bb0961dc5002b30e71abab64905dcb5867e994992d41f` |
| `execution_config.json` | `vit_journals`: `execution_config.json` | `545aed843851fdf6f6abf47f481acf50b51a459480a19c1ce6b43b8e4f6a9f68` |

The copied historical `freeze_gpu.json` has SHA-256 `b376a7292dd39211487994d401c3b19a92152036c1b1f35c5f9abdf6dcf20a68`. All other retained scientific dependency bytes come from the protocol archive. The source images are verified as files during preparation; decoding occurs only when an inference run begins.

## 3. Prepare the checkpoint and GPU runtime

The frozen backend requires `torch==2.11.0+cu130` and `torchvision==0.26.0+cu130`. It checks these version strings and fails on a mismatch. A matching installation command is:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cu130 \
  'torch==2.11.0+cu130' 'torchvision==0.26.0+cu130'
```

The recorded preparation check stops before GPU installation and teacher execution. For inference replay, use a Linux machine with a compatible NVIDIA driver, **two visible CUDA devices numbered 0 and 1**, and CPU affinity access to cores **0–3**. The unchanged collector assigns its two persistent workers to CPUs 0 and 1 and to the corresponding CUDA devices. Its frozen execution is eager float32, with one intra-op and one inter-op thread, no TF32 and no automatic precision or batch-size changes. It requests deterministic algorithms. A runtime that cannot satisfy those constraints should fail; changing the frozen code or configuration constitutes a different execution protocol.

The inherited `runtime_inventory.json` describes the earlier CPU preparation. The GPU version requirements are established by `model_backend.py` and the saved GPU worker setup records in `vit_journals`. The complete GPU software/hardware environment is not reconstructed by that CPU inventory. New elapsed times and floating-point hashes must be reported with the new machine's environment.

The checkpoint is the official torchvision `ViT_B_16_Weights.IMAGENET1K_V1` file, with its original 1,000-class head:

- Provider URL: <https://download.pytorch.org/models/vit_b_16-c867db91.pth>
- Bytes: `346328529`
- SHA-256: `c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9`

Create a second new study directory with either an existing checkpoint or an explicit provider download:

```sh
python reproduce/prepare_vit_inference.py \
  --archives archives --output work/vit_gpu_v2_study \
  --checkpoint /path/to/vit_b_16-c867db91.pth
```

Alternatively:

```sh
python reproduce/prepare_vit_inference.py \
  --archives archives --output work/vit_gpu_v2_study \
  --download-checkpoint
```

Choose one command. Both check the complete checkpoint digest and byte count before installing it at `weights/vit_b_16-c867db91.pth`. Downloading does not load or execute it. The original `weights/download_verification.json` remains unchanged. Do not run the archived `download_weights.py` in this restored directory: it would rewrite that freeze-bound provenance record. Dataset and checkpoint provider terms continue to apply.

## 4. Start a new collection in a new results directory

This runs all **400 main sources and 20 prespecified phase-order replays**. It is not a short smoke test. The workers persist across both phases, and replays begin only after every main source is complete. Provide sufficient GPU time and disk space for the full arrays and journals.

```sh
python work/vit_gpu_v2_study/collect_stage8.py validate \
  --study-root work/vit_gpu_v2_study \
  --freeze work/vit_gpu_v2_study/freeze_gpu_public.json

python work/vit_gpu_v2_study/collect_stage8.py run \
  --study-root work/vit_gpu_v2_study \
  --freeze work/vit_gpu_v2_study/freeze_gpu_public.json \
  --output-root reproduced/vit_gpu_v2_new \
  --authorize-inference
```

`--authorize-inference` is the collector's explicit execution switch. The output path must be separate from the deposited evidence. The collector uses B batches of at most 32, the frozen shared A prefix and batch-one A continuations. It does not choose a smaller source sample or adjust its sampling plans in response to results.

Each completed source gets a file manifest and `COMPLETE.json`; the overall collection writes `MAIN_COMPLETE.json`, `summary.json` and a final `COMPLETE.json`. The exhaustive phase saves a full `exhaustive/logits.npy` array for each eligible family. The program performs its own source integrity, A/B agreement and phase-order replay checks before accepting completion. If an interrupted run is resumed, use the same arguments plus `--resume`. Completed sources are verified; incomplete source directories are preserved and cause an explicit failure rather than silent recomputation or deletion.

## What a fresh run establishes

A new collection produces new teacher evaluations, score arrays, query records and timings under the recorded new environment and public profile. Retain the preparation receipt, both profiles, complete outputs and software/hardware information. Its records bind to the derived profile's hash, while the scientific input hashes remain those of the original study. A completed run can be compared with the archived labels, counts and certificates; equality of all raw floating-point bytes or elapsed times on different hardware is not assumed.

The historical **414 full exhaustive score matrices remain absent from the deposited evidence**. Running this procedure generates new matrices; it cannot recover or rehash the missing historical bytes. The separately deposited saved-trace verifier reconstructs exact interface keys and checks archived labels and top-two indices without fresh inference. Its successful result must not be reported as completion of the GPU commands above.

The same prespecified 400-source study and its 20 within-study replays are being executed again. This is a reproducibility run, not a new held-out validation set. The publication's original measured costs remain attached to its original execution, and any new costs should be kept separate.
