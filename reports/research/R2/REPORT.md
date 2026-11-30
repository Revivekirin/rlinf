# R2 — Module-wise Parameter Intervention

**Overall · FULL_PASS, verified on server5 and locally** · 2026-11-30 KST

| Stage | Status |
| --- | --- |
| R0/R1 evidence and group inventory | Verified locally from the sealed runs |
| CPU implementation tests | 33 research tests passed. Repository regression run recorded 150 passed, 1 skipped, and 15 subtests passed before the two unit-evidence tests were added. |
| GPU smoke | Server4 completed 21 of 21 units across seven groups and four saved R1 views. |
| Full sweep | Server5 reported 1,983 of 1,983 verified conditions across 661 groups on the 36 sealed R1 observations. No conditions remain. |
| Offline outcome validation | Server5 reported `FULL_PASS` for `/nfs6/jhkim/repos/rlinf/outputs/research/R2A/r2a-full-20261127T072939Z-3098626`. Local offline verification also returned `FULL_PASS` for all 1,983 units. The validator applies relative tolerance `1e-12` with zero absolute tolerance only to recomputed L2 summaries, after an observed local/server rounding difference of `3.55e-15`. Stored array hashes, tokens, raw deltas, and control checks remain exact. [Local result](../../../outputs/research/R2/r2a-summary-20261130/validation.json) [Locally verified smoke](../../../outputs/research/R2/r2a-smoke-20261127T072241Z-3098626/attempts/20261127T072242.104093Z.json) |

| Parameter region | Direct-owner groups | Aligned scalar elements |
| --- | ---: | ---: |
| DINOv2 | 195 | 303,230,976 |
| SigLIP | 172 | 427,680,704 |
| Visual projector | 3 | 71,385,600 |
| Transformer | 288 | 6,476,267,520 |
| LM input embedding and final norm | 2 | 131,338,240 |
| Shared LM output projection | 1 | 131,334,144 |
| **Total** | **661** | **7,541,237,184** |

R0-2 accounts for 982 aligned runtime tensors. The 661 direct-owner groups contain 608 groups with changed values and 53 `NO_UPDATE` groups. At the stored-value level, 1,870,875,515 elements differ and 5,670,361,669 are identical. Five GRPO-only value-head tensors (2,164,352 elements) are outside the loaded native policy and excluded as `UNSAFE`. The live storage alias check passed at smoke startup. [Inventory and checkpoint provenance](../../../outputs/research/R2/r2a-smoke-20261127T072241Z-3098626/manifest.json) · [R1 evidence](../R1/REPORT.md)

Each unit preserves raw action-bin logits, tokens, and decoded commands. Intermediate activations retain tensor hashes and L2/max-absolute differences to bound output size. Unit records include direct canonical/OOD effects and the within-pair response change in decoded command units. Stored R1 SFT results supply the unmodified SFT control. Live GRPO must match sealed R0 and R1 controls. Selected weights are checked against the original GRPO shards after restoration, and standard in-place changes outside the selection are checked with PyTorch version counters. The smoke verified exact GRPO restoration and unchanged non-selected parameter versions in all 21 units. All seven alpha=1 controls and all three conditions of the NO_UPDATE group matched the reference.

Across the full sweep, restored weights and non-selected parameter versions passed their checks for all 1,983 conditions. All 661 alpha=1 controls and the additional 106 alpha=0/0.5 NO_UPDATE controls reproduced GRPO exactly.

| Alpha | Groups with effective edits | Groups with nonzero paired response | Largest paired-response RMS | Effective relative weight L2 at largest response |
| --- | ---: | ---: | --- | ---: |
| 0.0 | 608 | 607 | 0.05082 · DINOv2 patch embedding projection | 1.180% |
| 0.5 | 607 | 606 | 0.04849 · SigLIP block 1 attention QKV | 0.140% |
| 1.0 | 0 | 0 | 0 | 0% |

At alpha=0.5, SigLIP block 24 `norm2` rounded back to GRPO under BF16. The LM final norm had an effective edit at both alpha=0 and 0.5. Its logits changed while the paired decoded action response stayed exactly zero. These findings apply to the 27 sealed R1 pairs. Closed-loop task success was outside scope.

![Effective parameter changes and direct canonical versus shifted action responses](figures/r2a-full-response.png)

*Left: effective edits only, one point per group and alpha. Right: per-region median across all groups at alpha=0.5, including NO_UPDATE groups. Action RMS uses 27 pairs × 8 steps × 7 decoded command components per condition. The canonical view is weighted once per pair. Weight change is relative to the original GRPO group L2 norm.*

[Group and alpha metrics](../../../outputs/research/R2/r2a-summary-20261130/group-alpha.csv) · [Suite and severity strata](../../../outputs/research/R2/r2a-summary-20261130/strata.csv) · [Full server run result](../../../outputs/research/R2/r2a-full-20261127T072939Z-3098626/attempts/20261127T122114.987338Z.json)

## Server4 reproduction

```bash
cd /nfs6/jhkim/repos/rlinf
conda activate base
PY="$PWD/upstream/RLinf/.venv-rlvr-libero-cu121/bin/python"
test -x "$PY" || PY=/nfs4/jhkim/repos/rlinf/upstream/RLinf/.venv-rlvr-libero-cu121/bin/python
test -x "$PY"
export PYTHONPATH="$PWD:$PWD/upstream/RLinf${PYTHONPATH:+:$PYTHONPATH}"
r1=outputs/research/R1/r1-capture-20261127T063211Z-3098626
run_id="r2a-full-$(date -u +%Y%m%dT%H%M%SZ)-$$"
"$PY" -B -m scripts.research.cli.intervene --r1 "$r1" --run-id "$run_id" --mode full &&
"$PY" -B -m scripts.research.cli.validate_intervention "outputs/research/R2A/$run_id" --r1 "$r1"
```

`--mode full` covers 661 groups on the 36 sealed R1 observations. To run in batches, add `--max-units N`; resume with the same mode and ID plus `--resume "outputs/research/R2A/$run_id"`. The coarse mode covers six parent groups and cannot satisfy the leaf sweep. R2-B is outside this run.

## R2-B · Closed-loop diagnostic

| Gate | Status |
| --- | --- |
| A · CPU and frozen protocol | PASS. R2-A revalidated as FULL_PASS. All alpha=0 selection inputs checked against their sealed measurements. [Frozen selection and cases](../../../outputs/research/R2B/r2b-gate-b-local-20261130/manifest.json) |
| B · Real simulator smoke | BLOCKED locally. The environment cannot import `robosuite`. 0 of 10 episodes. [Attempt](../../../outputs/research/R2B/r2b-gate-b-local-20261130/attempts/20261130T021809.900464Z.json) |
| C · Diagnostic outcomes | NOT_STARTED. Gate B is required. 0 of 60 episodes. |
| D · Independent outcomes | NOT_STARTED. An independent protocol is to be frozen after Gate C. |

**Candidates at alpha=0.** DINOv2 block 2 norm2, SigLIP block 20 norm2, projector fc3, transformer layer 8 attention v_proj, layer 29 MLP down_proj, LM input embedding, LM output projection, and LM final norm as the low-response control. Selection uses within-region ranks for paired response, camera contrast, and response per unit of effective weight change. Unmodified SFT and GRPO are controls. No independent or held-out outcomes entered selection.

R1 stores simulator state and camera evidence. R2-B regenerates the initial controller and physics state from the pinned BDDL and init files plus 15 settling steps, requiring exact agreement with R1 physical arrays and initial policy input. It compares regenerated controller state across the paired views. The evaluator queries fresh images after each chunk, uses native RLinf action preparation, and checks the task predicate after each action. An edit remains active throughout each episode. Gate B checks 32 steps on one Goal state and its two views, including repeated GRPO and alpha=1. Gate C uses one trial-0 state per original task, both views, a 520-step horizon, and the eight frozen candidates plus both controls.

Canonical and shifted success rates, paired gained/lost, and a plot remain unmeasured. The diagnostic uses three states from three original tasks, treating camera views as paired within state. The full CPU suite recorded 159 passed, 1 skipped, and 15 subtests passed. [CPU regression evidence](../../../outputs/research/R2B/r2b-regression-final-20261130/pytest.log)

### Run Gate B on server4

Sync the research code, config, and local `outputs/research/R2/r2a-summary-20261130/` directory to server4. Use the existing PLUS environment that supplies robosuite 1.4.1, MuJoCo 3.3.7, and the native CUDA policy dependencies.

```bash
cd /nfs6/jhkim/repos/rlinf
conda activate base
PY="$PWD/upstream/RLinf/.venv-rlvr-liberoplus-cu121/bin/python"
test -x "$PY" || PY=/nfs4/jhkim/repos/rlinf/upstream/RLinf/.venv-rlvr-liberoplus-cu121/bin/python
test -x "$PY"
export PYTHONPATH="$PWD:$PWD/upstream/RLinf${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
export MAGICK_HOME=/nfs4/jhkim/repos/rlinf/conda-envs/libmagick-plus
export LD_LIBRARY_PATH="$MAGICK_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
r1=outputs/research/R1/r1-capture-20261127T063211Z-3098626
r2a=outputs/research/R2A/r2a-full-20261127T072939Z-3098626
summary=outputs/research/R2/r2a-summary-20261130
smoke_id="r2b-smoke-$(date -u +%Y%m%dT%H%M%SZ)-$$"
"$PY" -u -B -m scripts.research.cli.intervene --evaluation closed-loop \
  --r1 "$r1" --r2a "$r2a" --r2a-summary "$summary" --run-id "$smoke_id" &&
"$PY" -B -m scripts.research.cli.validate_intervention "outputs/research/R2B/$smoke_id" \
  --r1 "$r1" --evaluation closed-loop
```

After `SMOKE_PASS`, use a fresh run ID and add `--rollout-phase diagnostic --smoke-run "outputs/research/R2B/$smoke_id"`. Batch with `--max-units N` and resume using the same IDs/options plus `--resume "outputs/research/R2B/$run_id"`. Gate C refuses to start unless the matching Gate B artifacts pass validation.
