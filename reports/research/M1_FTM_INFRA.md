# M1-0 / M1-1: FTM training infrastructure

No FTM training, GPU smoke test, shifted-camera generation, or pinned-upstream modification was performed.

## Implementation

**VERIFIED in code.** `scripts/research/models/ftm.py` attaches zero-initialized per-channel gamma/beta at `vision_backbone`'s fused `[B,256,2176]` output by a scoped output-replacement hook. The hook is active for both native `predict_action_batch` inference and the differentiable `default_forward` path, then removes itself explicitly. The attachment freezes the original policy and exposes only `ftm.gamma` and `ftm.beta` to the optimizer; detachment restores the policy's original parameter-gradient and train/eval flags. The pinned upstream model file is unchanged.

**VERIFIED in code.** `scripts/research/data/expert_rlds.py` reads the existing original RLDS with the external `vla-rlvr` episode reader and auditor; it checks selected source episode hashes against the archived expert audit, source-shard file digests, protocol-specific split IDs, and explicit source-bound pre-action timing evidence. The present archive lacks verified producer/timing evidence, so the gate intentionally blocks training. `scripts/research/data/action_labels.py` supplies the previously audited simulator-to-policy conversion, 256-edge tokenizer, eight-step chunks, and 56-position terminal mask.

**VERIFIED in code.** `scripts/research/models/supervised_oft.py` calls the policy's own image processor and exact native prompt, then invokes `default_forward` with autograd enabled. `scripts/research/metrics/supervised_action.py` slices native action positions `[patches+prompt_length-1 : +56]`, restricts vocabulary to `[31744:32000]`, and averages cross-entropy only over valid positions. Expert tokens never enter model embeddings. `scripts/research/models/ftm_checkpoint.py` saves only gamma/beta plus architecture, source checkpoint, source-data hashes, full action stats, and training settings. `scripts/research/cli/ftm.py` orchestrates gated nominal preflight/training and offline R1-pair inference using the existing loader, checkpoint audit, camera-pair validator, and action metrics.

## Validation and limits

**VERIFIED locally, 2026-11-30.** `python3 -B -m unittest tests.research.test_action_labels tests.research.test_expert_rlds tests.research.test_ftm_training -v`: 13 tests total, 8 passed, 0 failed, 5 PyTorch-dependent tests skipped because local Python has no PyTorch. Passed: four native action checks; source timing/strict task gate; source inventory; seen-task state/camera split gate; pinned upstream action-source hash. Skipped: zero identity/hook/freeze/gradients and optimizer scope; native logit/loss masking; native processor; adapter checkpoint; shared inference/training hook. `git diff --check` passed; both pinned upstream worktrees are clean. No real-model numerical equivalence is claimed.

| Result | Test methods |
| --- | --- |
| PASS | `test_255_centers_and_256_admissible_ids`, `test_arm_round_trip_is_within_half_bin`, `test_checkpoint_mask_and_gripper_inverse`, `test_chunk_order_and_terminal_mask` |
| PASS | `test_requires_timing_provenance_and_task_disjoint_split`, `test_protocol_split_allows_seen_tasks_but_rejects_state_and_camera_leakage`, `test_source_inventory_detects_changed_shard`, `test_pinned_upstream_action_source_is_unchanged` |
| SKIP (no local torch) | `test_zero_identity_attachment_removal_and_gradients`, `test_inference_and_training_entry_points_share_attachment`, `test_native_logit_slice_and_masked_cross_entropy`, `test_training_uses_native_prompt_and_processor`, `test_adapter_only_checkpoint` |
| FAIL | None |

**BLOCKED server execution.** `server4` is not resolvable from this desktop sandbox; the requested out-of-sandbox SSH retry was rejected by automatic approval review. Therefore no server PyTorch test is reported as passed or failed. Run the exact CPU-only command below on `server4` after the local M1 files are available there; report each test's result before any training.

**VERIFIED archive and reader; BLOCKED physical timing.** The archived `openvla/modified_libero_rlds` revision is `a7c9ae18499b6eea8a32f78a9302327b752b1b5f`: Goal 428 episodes/18 inventoried files (source digest `37f4a8c1...2186381`), Spatial 432/18 (`c61f8b4e...38fbcee9c`), LIBERO-10 379/34 (`77b21fc2...6ebebd1e3a9e`). `experiments/fewshot_sft/prepare_dataset.py` reads TFDS steps, and `experiments/dataset_analysis/audit.py` records episode payload hashes. User-provided server checks matched the first episode payload for all three suites (112, 110, 214 steps), not the full archive. The retrieved builder at revision `6174b0b...` pairs `obs/agentview_rgb[i]` with `actions[i]`; the OFT regeneration loop records the current observation and action before `env.step(action)`. Its own retrieval record says the builder revision is **not authenticated as the pinned RLDS producer**. The TFRecord payload checks cannot establish the original HDF5 image/action timing without that producer link or matched source HDF5 records. Pre-action alignment therefore remains INFERRED, and the timing gate remains closed.

**BLOCKED expert reconstruction.** The two documented server roots `/nfs4/jhkim/repos/vla-rlvr/data` and `/nfs4/jhkim/repos/rlinf/upstream/LIBERO-plus/libero/datasets` yielded zero HDF5 in the user-provided check; the corresponding local roots also have none. This is not a scan of every server mount. RLDS exposes 8D EEF state, 7D joints, images and actions, but not flattened MuJoCo state, controller state or episode XML. The historical `episode_metadata.file_path` points to `/iris/u/moojink/prismatic-dev/LIBERO/libero/datasets/regenerated--no_noops/<suite>/<task>_demo.hdf5`; it is a source-location lead, not an accessible acquisition URL. LIBERO-PLUS documents [RLDS](https://huggingface.co/datasets/Sylvest/libero_plus_rlds), [LeRobot](https://huggingface.co/datasets/Sylvest/libero_plus_lerobot) and [per-suite data](https://huggingface.co/datasets/Sylvest/libero_plus_data_4suite/tree/main), but those are separate distributions whose HDF5 state/XML schema and alignment have not been verified. Safe alternatives are obtaining the original regenerated HDF5 from its custodian, or reconstructing and validating a new expert rollout from original demo actions and task XML with per-step state/error checks. Neither is available as an aligned shifted-camera dataset now. No download or trajectory generation occurred.

The timing evidence JSON required by `audit_and_split` must contain `status: VERIFIED`, `alignment: pre_action`, the pinned `source_revision`, `source_files_sha256` and `dataset_name` from the audited RLDS archive, and hashed file evidence for `producer_identity`, `image_action_alignment`, and `state_action_alignment`. This file must record actual source review; do not fabricate it to bypass the gate.

**VERIFIED split semantics in code.** Schema 1 remains strict original-task-disjoint. Schema 2 requires explicit `protocol`, source-bound episode lists and an `episode_groups` entry for every episode containing `trajectory_id`, `physical_state_ids` and `camera_ids`. `seen_task_unseen_state` allows task/camera overlap but requires every held-out task seen during adaptation and disjoint episode, trajectory and physical-state IDs. `seen_task_unseen_camera` adds disjoint camera IDs. `unseen_task_unseen_camera` requires disjoint original tasks and cameras as well as trajectory/state separation. All renderings of a physical state must have the same ID and partition. These are manifest validation rules, not proof that supplied IDs map to actual simulator states; that provenance must be audited before shifted-camera work. The current loader emits nominal images only.

## Later commands

After the new files are present on the server, run the CPU checks first:

```bash
cd /nfs4/jhkim/repos/rlinf
source upstream/RLinf/.venv-rlvr-libero-cu121/bin/activate
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python -B -m unittest \
  tests.research.test_action_labels tests.research.test_expert_rlds \
  tests.research.test_ftm_training -v
```

After the timing and split evidence files exist, a nominal preflight is read-only. It hashes the source shards and verifies the pinned checkpoint:

```bash
python -B -m scripts.research.cli.ftm preflight \
  --role grpo --checkpoint-root /nfs4/jhkim/repos/rlinf/checkpoints \
  --expert-root /nfs4/jhkim/repos/vla-rlvr --suite goal \
  --timing-evidence /ABS/PATH/goal-timing.json \
  --split /ABS/PATH/goal-task-split.json
```

Only after that preflight and the CPU tests pass, the following **later** command runs one nominal-path optimization update. It is not shifted-camera adaptation:

```bash
python -B -m scripts.research.cli.ftm train-nominal \
  --role grpo --checkpoint-root /nfs4/jhkim/repos/rlinf/checkpoints \
  --expert-root /nfs4/jhkim/repos/vla-rlvr --suite goal \
  --timing-evidence /ABS/PATH/goal-timing.json \
  --split /ABS/PATH/goal-task-split.json \
  --max-updates 1 --lr 0.0001 \
  --output /ABS/PATH/NEW-adapter-directory
```

The following **later** command uses the existing native inference path for offline R1 camera pairs. It reports action differences, not task success:

```bash
python -B -m scripts.research.cli.ftm evaluate-r1 \
  --role grpo --checkpoint-root /nfs4/jhkim/repos/rlinf/checkpoints \
  --adapter /ABS/PATH/NEW-adapter-directory \
  --r1 /nfs4/jhkim/repos/rlinf/outputs/research/R1/r1-capture-20261127T063211Z-3098626 \
  --output /ABS/PATH/NEW-r1-ftm-comparison.json
```

Replace `--role grpo` with `--role sft` and use a separately trained adapter for the SFT policy. The adapter checkpoint loader rejects a source-checkpoint identity mismatch.
