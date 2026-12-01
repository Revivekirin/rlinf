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

- `models/fla.py` defines rank-configurable low-rank A/B updates with zero-initialized B and scoped SigLIP hooks. The R0 GRPO runtime inventory records 27 SigLIP ViT blocks; each has `mlp.fc1` `[4304,1152]` and `mlp.fc2` `[1152,4304]`. The default 54 targets yield **4,713,984** trainable scalars at rank 16, versus FTM's 4,352. Runtime path and shape checks reject a different backbone. DINOv2, projector and language model are excluded. The [original FLA paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_VLA_Models_Are_More_Generalizable_Than_You_Think_Revisiting_Physical_CVPR_2026_paper.pdf) describes SigLIP ViT linear adaptation, but does not enumerate these exact layer paths; the fc1/fc2 selection is a **RLinf-specific INFERENCE** consistent with the parameter scale, and must be frozen as an explicit preregistration before a run. Paper results for π0.5 do not transfer numerically to OpenVLA-OFT.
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

**Server M2 CPU follow-up.** The user ran all four new fixtures with CUDA disabled: FLA identity/gradients/checkpoint, one-shot chunk/mask, and batch resume/seal passed; adapter closed-loop scope failed because its test double called `.numpy()` on an already NumPy action array. The fixture now asserts the native preparation input shape/type and returns a NumPy copy. The corrected fixture has not yet been rerun on the server, so M2 CPU status remains **3 passed, 1 pending recheck**; no real-model inference result is implied.

## Remaining implementation limits

The shared runner currently handles one suite per source-only invocation and deterministic episode order. Multi-suite/task-balanced sampling remains to be added before a combined-suite comparison. The M2 evaluation batch primitive can seal and resume supplied cases, but no exposure-audited M2 case scheduler, independent sealed set, or cross-arm paired summary exists yet. The one-shot NPZ contract is an ingestion format, not evidence that camera reconstruction or expert pre-action alignment has occurred. Recorded identity strings and evidence-file hashes alone cannot prove simulator state equivalence. No source, one-shot or integration `VERIFIED` evidence was created here.

## Exact next executable stage

Run only the new lightweight CPU tests on the existing PyTorch/NumPy-enabled server checkout after copying these changes there:

```bash
cd /nfs6/jhkim/repos/rlinf
source upstream/RLinf/.venv-rlvr-libero-cu121/bin/activate
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover \
  -s tests/research -p 'test_m2_adapters.py' -v
```

Then authenticate the pinned RLDS producer/build timing or obtain independently aligned expert trajectories, and prepare an exposure-audited, sealed M2 evaluation manifest. No training or GPU command is executable under the current gates.
