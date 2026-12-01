# M2 controlled FTM/FLA baselines — implementation status

Date: 2026-12-01. This report extends [M1](../M1_FTM_INFRA.md). No M2 model was trained or evaluated.

## Frozen protocol

| Arms | Initialization | Adapter | Supervision | Primary evaluation |
| --- | --- | --- | --- | --- |
| B0/B1 | SFT/GRPO | None | None | Matched, sealed Camera cases |
| B2/B3 | SFT/GRPO | FTM | Verified nominal RLDS only | Unseen LIBERO-PLUS Camera; nominal retention |
| B4/B5 | SFT/GRPO | FTM | One verified expert trajectory per task/adaptation camera | Seen and unseen cameras on distinct physical states; nominal retention |
| B6/B7 | SFT/GRPO | FLA | Same verified nominal RLDS as B2/B3 | Same sealed cases as B2/B3 |
| B8/B9 | SFT/GRPO | FLA | Same verified one-shot source as B4/B5 | Same sealed cases as B4/B5 |

SFT and GRPO adapters start independently from their respective frozen checkpoint. Source-only training excludes all LIBERO-PLUS observations, state pairs, outcomes and rewards. One-shot Camera is target-supervised adaptation and cannot be described as zero-shot. Both use native RGB/language input, eight-by-seven action chunks, checkpoint q01/q99 statistics, native gripper conversion and 56 parallel action placeholders. Evaluation must match task, initial state, camera, seed, horizon and native action preparation across arms. Historical R1/R2, pilot and the six exposed `heldout_v1` Camera cases are diagnostic; the remaining old held-out variants are only candidates pending exposure and state/geometry audit. No final M2 case set is yet sealed.

## Implemented

- `models/fla.py` defines rank-configurable low-rank A/B updates with zero-initialized B and scoped SigLIP hooks. The R0 GRPO runtime inventory records 27 SigLIP ViT blocks; each has `mlp.fc1` `[4304,1152]` and `mlp.fc2` `[1152,4304]`. The 54 targets yield **4,713,984** trainable scalars at rank 16, versus FTM's 4,352. The complete target paths and shapes are now frozen in `configs/research/m2_fla_siglip_mlp_r16.json` against the R0 inventory SHA-256; the runner checks this file before loading the policy. Runtime path and shape checks reject a different backbone. DINOv2, projector and language model are excluded. This baseline is named **`rlinf_siglip_mlp_fla_r16`**, not paper-faithful FLA.
- `models/ftm.py` remains the single fused-output FTM implementation. Its attachment now rejects simultaneous FLA. Both adapters preserve the native inference method and differentiable `default_forward` by hooking the same live model.
- `models/ftm_checkpoint.py` now supports adapter-only FLA matrices and one-shot FTM metadata, and compares live checkpoint config/statistics/upstream hashes when supplied. FLA reload verifies target names and tensor dimensions.
- `data/expert_rlds.py` retains the source-bound nominal timing gate. It adds a one-shot manifest with hashed episode NPZ files, expert/camera/pre-action evidence references, task/demo/state/camera identities, calibrated camera geometry, partition checks, native RGB/action/state shapes, action-statistics hash, eight-step chunks and terminal masks. Same-state renderings may coexist in one partition; cross-partition state/trajectory leakage and unseen-camera identity/geometry overlap are rejected. The supplied provenance identities still require external authentication.
- `configs/research/m2_baselines.json` freezes B0–B9 identities and the proposed first schedule. `cli/ftm.py` adds one shared FTM/FLA runner for source-only and one-shot data, checks the requested arm and schedule against that plan, uses deterministic source order, AdamW, batch one, configurable accumulation/rank/updates, adapter-only clipping and loss/count/runtime/resource metadata. The legacy `train-nominal` CLI is disabled because it lacks M2 integration gating. `models/rlinf_oft.py` loads either adapter into a scoped attachment. `experiments/closed_loop.py` adds `rollout_with_adapter` and an immutable, resumable M2 episode batch primitive. They reuse the native policy decoder, `prepare_actions_for_libero`, fresh-observation rollout, R2 simulator opening and cleanup. R2 cases/results were not edited.

## Verification and gates

| Gate | Status | Evidence / next requirement |
| --- | --- | --- |
| A — nominal data | **BLOCKED** | Goal/Spatial/LIBERO-10 source inventories and sampled episode payloads matched on server, but producer identity and pre-action image/action timing of the pinned RLDS are unverified. Placeholder TFDS metadata adds no provenance. Keep `audit_and_split` closed. |
| A — one-shot data | **BLOCKED** | No accessible aligned expert trajectory plus camera render dataset or sealed adaptation/evaluation split. Historical 30 regenerated HDF5 paths under `/iris/.../regenerated--no_noops` are unavailable. A newly and independently verified dataset is eligible; the old HDF5 is not mandatory. |
| B — real-model integration | **BLOCKED** | No real checkpoint zero-identity, gradient/freeze, 56-logit, decode, save/reload, buffer/mode or memory check has run. The runner requires a checkpoint-bound record with hashed evidence for each of ten checks; a self-labeled `VERIFIED` JSON alone is insufficient. Authenticate actual bounded integration artifacts before invoking training. |
| C — bounded training path | **BLOCKED** | Requires A and B, then finite masked CE, adapter-only gradients, valid checkpoint and leak-free manifest on the real model. |
| D — B2–B9 training | **BLOCKED** | No run. Do not use target outcomes for schedule selection. Proposed initial source-compatible setting: AdamW, lr `1e-4`, batch one, gradient accumulation one, 1,000 updates, rank 16 for FLA, one seed; freeze source IDs and budget first. This is not claimed optimal. |
| E — B0–B9 closed-loop evaluation | **BLOCKED** | Requires a separately sealed and exposure-audited Camera set, matching nominal cases, Gate B and completed adapted checkpoints for B2–B9. B0/B1 frozen controls also await the sealed M2 protocol. |

**CPU results.** The prior 13 M1 fixtures passed on server4 with CUDA disabled (4 action, 3 RLDS, 6 FTM; no failures/skips). On this local checkout, four action tests, three RLDS gate tests and the pinned upstream hash test passed: **8 passed, 0 failed, 9 skipped** across the selected 17 tests. Five M1 PyTorch fixtures and four new M2 fixtures (one-shot manifest/chunk mask; FLA identity/gradients/checkpoint; adapter closed-loop scope; episode batch resume and seal) were skipped locally because this Python lacks NumPy/PyTorch. Syntax compilation and `git diff --check` passed. The new M2 PyTorch/NumPy tests require the server CPU environment; no real-model or GPU test was run.

**Server M2 CPU follow-up, verified from user-provided server output.** After updating the checkout to `77231c1`, the user reran all four new fixtures with CUDA disabled: adapter closed-loop scope and native action preparation, FLA identity/gradients/checkpoint, episode batch resume/seal, and one-shot chunk/mask **all passed (4 passed, 0 failed, 0 skipped; 0.136 s)**. The earlier test-double error is resolved. These are lightweight CPU fixtures, not real-model inference.

**Current next-stage local checks.** The new development-manifest provenance test passed. The other five M2 fixtures, including the newly frozen FLA target-list check, were skipped locally because this Python has no NumPy/PyTorch. AST/JSON validation and `git diff --check` passed. The extended six-test M2 suite needs a server CPU rerun; the earlier four-pass server result does not cover the two new checks.

## Next-stage readiness audit

**FLA target equivalence — VERIFIED scope, BLOCKED exact paper mapping.** The [CVPR paper §3.4](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_VLA_Models_Are_More_Generalizable_Than_You_Think_Revisiting_Physical_CVPR_2026_paper.pdf) says LoRA is applied to linear layers inside the SigLIP ViT. Its [supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Li_VLA_Models_Are_CVPR_2026_supplemental.pdf) says 27 ViT layers and reports rank-16 ablations, but neither source specifies whether attention `qkv`/`proj`, feed-forward `fc1`/`fc2`, or both are targeted. No author implementation mapping was verified. Similarity between the paper's rounded 4.7M and RLinf's exact 4,713,984 parameters is insufficient evidence of identical target modules. Current FLA remains the explicitly frozen **RLinf-specific MLP-only** baseline. The paper uses π0.5 and a different visual/action architecture; its hyperparameters and success rates are not RLinf measurements.

**Data readiness — both protocols BLOCKED.** Source-only Goal/Spatial/LIBERO-10 RLDS shard inventories were matched on server, but the pinned TFRecord producer and `image[t]`/`action[t]` pre-action timing remain unauthenticated. The [official LIBERO-PLUS LeRobot metadata](https://huggingface.co/datasets/Sylvest/libero_plus_lerobot/blob/main/meta/info.json) identifies 14,347 episodes, 40 tasks, front/wrist RGB videos at 256×256, 8D observation state and 7D action; its [episode metadata](https://huggingface.co/datasets/Sylvest/libero_plus_lerobot/raw/main/meta/episodes.jsonl) gives task and length but no camera pose, flattened simulator state or state/action provenance. This establishes that an action-labeled candidate distribution exists, **not** a verified one-shot camera trajectory aligned to an evaluation state. The [official PLUS RLDS archive](https://huggingface.co/datasets/Sylvest/libero_plus_rlds/tree/main) and [four-suite archives](https://huggingface.co/datasets/Sylvest/libero_plus_data_4suite/tree/main) are large published distributions; their compressed payload schema and producer links have not been authenticated, and none was downloaded. Local pinned PLUS code `scripts/create_dataset.py` records `obs = env.step(action)` while retaining `actions[j]` and `states[j]`; its output would pair a post-action image with that action unless corrected. This source inspection does not prove the hosted archives were built by that exact script. Neither protocol can be selected for training yet.

**Exposure audit — VERIFIED local records; final independence BLOCKED.** Manifest-only inspection, without reading evaluation outcomes, found 80 pilot Camera variants and 161 held-out Camera variants with no variant-ID overlap. R1 records nine shifted Camera variants across nine physical state IDs (`s00`–`s02`). R2-B Gate B reuses one R1 state. R2-B independent Gate C/D plans use six held-out Camera variant IDs (`goal:700,732`, `object:654,672`, `spatial:621,684`) and 12 state IDs (`s03`–`s04`). R2-A and later R1 analyses reference the existing R1 captures. Thus 155 held-out Camera variant IDs remain **candidates**, not certified unexposed state/camera cases: the held-out manifest contains variant IDs but no physical-state or realized camera-pose assignment, and completeness of external/server exposure records is unverified.

**Development manifest — IMPLEMENTED, not final evaluation.** `configs/research/m2_dev_gateb_grpo_v1.json` is the tracked source snapshot, materialized locally as `outputs/research/M2/m2-dev-gateb-grpo-v1/manifest.json` with SHA-256 seal `c50ea06a3afce34a4ac49dfcdc19901f0bebc3a104dd58088253cf969349e2ce`. The output path is ignored by Git; materialize it independently on the server from the tracked snapshot before using it. It contains one previously exposed GRPO nominal/Camera pair, exact R1 observation state and camera geometry, horizon 32, seed 3101, checkpoint identity and hashes of the R1/R2-B source manifests. It was selected from case manifests without opening outcome files. The existing M2 batch runner now rechecks these source hashes and case identities on resume. This is suitable only for engineering development; no new final set was sealed.

**Real-model integration — BLOCKED.** The local workspace has no usable CUDA/PyTorch checkpoint runtime, and no bounded 7B execution was performed here. The prior 13 M1 and four M2 server CPU fixtures are not real-model identity, gradient, decode, checkpoint, buffer or simulator evidence. No integration record was manufactured. Gate B remains closed, so Gate C/D/E, training and closed-loop measurement remain blocked.

## Remaining implementation limits

The shared runner currently handles one suite per source-only invocation and deterministic episode order. Multi-suite/task-balanced sampling remains to be added before a combined-suite comparison. The M2 evaluation batch primitive can seal and resume supplied cases, but no exposure-audited M2 case scheduler, independent sealed set, or cross-arm paired summary exists yet. The one-shot NPZ contract is an ingestion format, not evidence that camera reconstruction or expert pre-action alignment has occurred. Recorded identity strings and evidence-file hashes alone cannot prove simulator state equivalence. No source, one-shot or integration `VERIFIED` evidence was created here.

## Exact next executable stage

After syncing these changes, run the extended lightweight CPU tests on the existing server environment. The new target-list and development-manifest checks have **not** yet run there:

```bash
cd /nfs6/jhkim/repos/rlinf
source upstream/RLinf/.venv-rlvr-libero-cu121/bin/activate
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover \
  -s tests/research -p 'test_m2_adapters.py' -v
```

To materialize the already frozen **development-only** pair on the server, without overwriting existing results:

```bash
cd /nfs6/jhkim/repos/rlinf
python -B - <<'PY'
import hashlib, json
from pathlib import Path
source = Path('configs/research/m2_dev_gateb_grpo_v1.json')
out = Path('outputs/research/M2/m2-dev-gateb-grpo-v1')
payload = source.read_bytes()
digest = hashlib.sha256(payload).hexdigest()
if out.exists():
    assert (out / 'manifest.json').read_bytes() == payload
    assert json.loads((out / 'manifest-seal.json').read_text())['sha256'] == digest
else:
    out.mkdir(parents=True)
    (out / 'manifest.json').write_bytes(payload)
    (out / 'manifest-seal.json').write_text(json.dumps({'sha256': digest}, indent=2) + '\n')
    (out / 'episodes').mkdir()
print('development manifest:', out, digest)
PY
```

Then authenticate the pinned RLDS producer/build timing or obtain independently aligned expert trajectories, and prepare an exposure-audited final M2 evaluation manifest. No training or GPU command is executable under the current gates.
