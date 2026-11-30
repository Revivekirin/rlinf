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
| B · Real simulator smoke | Server4 runner and separate offline validator both reported SMOKE_PASS for `r2b-smoke-20261130T023017Z-3579662`, covering all 10 planned episodes. All reached the 32-step smoke horizon. Local artifact transfer is pending. |
| C · Diagnostic outcomes | DIAGNOSTIC_PASS on server4 and in local offline verification. All 60 planned episodes verified. [Full outcome summary](../../../outputs/research/R2B/r2b-diagnostic-summary-20261130/validation.json) |
| D · Independent outcomes | HELDOUT_PASS on server4 and locally. All 144 episodes and the engineering checks verified. [Outcome summary](../../../outputs/research/R2B/r2b-independent-summary-20261130/validation.json) |

**Candidates at alpha=0.** DINOv2 block 2 norm2, SigLIP block 20 norm2, projector fc3, transformer layer 8 attention v_proj, layer 29 MLP down_proj, LM input embedding, LM output projection, and LM final norm as the low-response control. Selection uses within-region ranks for paired response, camera contrast, and response per unit of effective weight change. Unmodified SFT and GRPO are controls. No independent or held-out outcomes entered selection.

R1 stores simulator state and camera evidence. R2-B regenerates the initial controller and physics state from the pinned BDDL and init files plus 15 settling steps, requiring exact agreement with R1 physical arrays and initial policy input. It compares regenerated controller state across the paired views. The evaluator queries fresh images after each chunk, uses native RLinf action preparation, and checks the task predicate after each action. An edit remains active throughout each episode. Gate B checks 32 steps on one Goal state and its two views, including repeated GRPO and alpha=1. Gate C uses one trial-0 state per original task, both views, a 520-step horizon, and the eight frozen candidates plus both controls.

| Policy | Canonical successes | Shifted successes | Shifted gained / lost vs GRPO |
| --- | ---: | ---: | ---: |
| SFT and GRPO, each | 2/3 | 0/3 | 0 / 0 |
| DINOv2 B2 norm2 | 2/3 | 1/3 | 1 / 0 |
| Transformer L8 attention v_proj | 2/3 | 1/3 | 1 / 0 |
| Transformer L29 MLP down_proj | 2/3 | 1/3 | 1 / 0 |
| Other five rollbacks, each | 2/3 | 0/3 | 0 / 0 |

All canonical outcomes matched GRPO state by state. All three shifted gains occurred on the same Object state and camera. The denominator is one state per original task, with two paired views per state. Gate D results are reported below.

![R2-B diagnostic outcomes by policy and camera](figures/r2b-diagnostic-outcomes.png)

*Diagnostic set, three original tasks and three physical states, two views per state. Original SFT and GRPO plus eight single-group alpha=0 rollbacks. All 60 episodes verified, with zero incomplete or invalid cases.*

The full CPU suite recorded 159 passed, 1 skipped, and 15 subtests passed. [CPU regression evidence](../../../outputs/research/R2B/r2b-regression-final-20261130/pytest.log)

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

### Gate D · Independent validation

**D0 PASS for the CPU protocol.** The diagnostic run was revalidated at 60/60. The frozen policies are SFT, GRPO, and four alpha=0 rollbacks from Gate C: DINOv2 block 2 norm2, transformer layer 8 v_proj, transformer layer 29 down_proj, and projector fc3 as the negative control. [Frozen protocol](../../../outputs/research/R2B/r2b-d2-local-20261130/manifest.json)

| Subset | Tasks | Physical states | Views per state | Episodes |
| --- | ---: | ---: | ---: | ---: |
| Screened task families, new states and shifted cameras | 3 | 6 | 2 | 72 |
| New original tasks and shifted cameras | 3 | 6 | 2 | 72 |
| **Total** | **6** | **12** | **2** | **144** |

Trials 3 and 4 are disjoint from R1/R2-A and Gate C. The shifted camera IDs come from the pinned heldout manifest and exclude R1 and pilot IDs. The new tasks are new to this screening sequence. Historical nominal or external exposure remains possible. Same-simulator state and camera geometry are measured and sealed before policy execution. Duplicate physical states or shifted geometry overlapping R1 block the run.

**D1 PASS:** 162 tests passed, 1 skipped, and 15 subtests passed. [Test log](../../../outputs/research/R2B/r2b-d1-20261130/pytest.log) **D2 PASS on server4:** run `r2b-independent-20261130T055801Z-3655414` reported 12/144 verified episodes and `engineering: PASS`. **D3 HELDOUT_PASS on server4 and locally:** `r2b-independent-20261130T055801Z-3655414` reported 144/144 episodes with `engineering: PASS`. The cap is 74,880 action steps, with at most 24 episodes per batch. Gate C used 22,775 actual steps and 2,858 policy queries. At equal workload per episode, Gate D projects 54,660 steps and about 6,859 queries. Measure Gate C wall time on its original server before Gate D. The wall-time estimate is 2.4× that measurement and must stay within four hours for this protocol.

Run D2 in the same PLUS/CUDA environment and with the exports above. Sync the new code and config first. A fresh D2 ID will also be the ID for later D3 batches.

```bash
cd /nfs6/jhkim/repos/rlinf
d=outputs/research/R2B/r2b-diagnostic-20261130T023745Z-3579662
wall=$("$PY" -B - "$d" <<'PY'
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

attempts = sorted((Path(sys.argv[1]) / "attempts").glob("*.json"))
for path in reversed(attempts):
    data = json.loads(path.read_text())
    if data.get("status") == "DIAGNOSTIC_PASS":
        start = datetime.strptime(data["started_utc"], "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc)
        seconds = path.stat().st_mtime - start.timestamp()
        if seconds <= 0:
            raise SystemExit("Use the original server attempt file to measure wall time")
        print(seconds)
        break
else:
    raise SystemExit("No passing Gate C attempt found")
PY
)
run_id="r2b-independent-$(date -u +%Y%m%dT%H%M%SZ)-$$"
printf 'Run ID: %s · Gate C wall seconds: %s\n' "$run_id" "$wall"
"$PY" -u -B -m scripts.research.cli.intervene --evaluation closed-loop \
  --rollout-phase independent --diagnostic-run "$d" --engineering \
  --gate-c-wall-seconds "$wall" --r1 "$r1" --r2a "$r2a" \
  --r2a-summary "$summary" --run-id "$run_id"
```

D2 executes the first preregistered paired state under all six policies. Its expected result is `PARTIAL`, `engineering: PASS`, `episodes: 12`, `expected: 144`. After confirming that result, resume with the same arguments and ID, replacing `--engineering` with `--max-units 24 --resume "outputs/research/R2B/$run_id"`. Keep the original wall-time input or omit it on resume to reuse the frozen value. The offline validator uses `--evaluation closed-loop --r1 "$r1"` and the run directory. `HELDOUT_PASS` requires 144 verified episodes.


| Policy | Canonical /12 | Shifted /12 | Shifted gained / lost vs GRPO | Shifted on new states /6 | Shifted on new tasks /6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRPO | 10 | 3 | 0 / 0 | 2 | 1 |
| SFT | 7 | 1 | 0 / 2 | 1 | 0 |
| DINOv2 B2 norm2 | 10 | 2 | 0 / 1 | 2 | 0 |
| L8 attention v_proj | 10 | 1 | 1 / 3 | 1 | 0 |
| L29 MLP down_proj | 9 | 2 | 1 / 2 | 2 | 0 |
| Projector fc3 control | 8 | 2 | 1 / 2 | 2 | 0 |

All three shifted gains, including the negative control, occurred on the same Spatial state `libero_spatial-t01-s03`. Each edit had lower aggregate shifted success than GRPO. None of the four edits recovered the one shifted success GRPO recorded on the new-task subset. On canonical views, L29 down_proj lost one matched GRPO success and fc3 lost two. DINOv2 and L8 v_proj retained all canonical outcomes.

![Gate D independent outcomes and paired shifted differences](figures/r2b-independent-outcomes.png)

*Independent run, six original tasks and 12 physical states with two paired views each. Original SFT and GRPO plus four single-group alpha=0 rollbacks. All 144 planned episodes verified, zero incomplete or invalid cases. Intervals are descriptive 95% task-cluster bootstrap intervals.*

The intervals use six task clusters and reach or include zero for each shifted rollback difference. Gate C's gain on one Object state did not yield a net shifted improvement in Gate D. Retain GRPO as the reference and record this as a failed replication of an aggregate gain on the chosen independent design. Hold R3/R4 pending a separate rationale. [Full locally verified outcomes](../../../outputs/research/R2B/r2b-independent-summary-20261130/validation.json)
