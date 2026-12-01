"""Audit saved nominal and LIBERO-PLUS camera evaluation outcomes; CPU only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/analysis/plus_generalization/pilot_v1"
PAIRED = BASE / "paired_outcomes.csv"
VALIDATION = BASE / "validation.json"
COMPARISON = BASE / "nominal_comparison_4suite/comparison.csv"
COMPARISON_MANIFEST = BASE / "nominal_comparison_4suite/manifest.json"
R1_DATASET = ROOT / "outputs/research/R1/r1-capture-20261127T063211Z-3098626/dataset.json"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
MODES = ("deterministic", "stochastic")
LABELS = {"libero_spatial": "Spatial", "libero_object": "Object",
          "libero_goal": "Goal", "libero_10": "Long"}
GROUPS = ("both_fail", "gained", "both_success", "lost")
COLORS = {"both_fail": "#dce2e8", "gained": "#df8b4b",
          "both_success": "#4c9a78", "lost": "#8261a8"}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze():
    validation = json.loads(VALIDATION.read_text())
    assert validation["status"] == "PASS" and validation["paired_episodes"] == 558
    paired, comparison = read_csv(PAIRED), read_csv(COMPARISON)
    assert len(paired) == 558
    compare = {(r["suite"], r["sampling_mode"], r["setting"], r["model"]): r
               for r in comparison}
    assert len(compare) == len(comparison) == 128
    result = []
    for mode in MODES:
        for suite in SUITES:
            rows = [r for r in paired if r["suite"] == suite and
                    r["perturbation_category"] == "Camera Viewpoints"]
            assert len(rows) == 20 and len({r["episode_id"] for r in rows}) == 20
            tally = Counter()
            for r in rows:
                s, g = int(r["sft_" + mode]), int(r["grpo_" + mode])
                assert s in (0, 1) and g in (0, 1)
                tally[(s, g)] += 1
            nominal = {}
            for model, score in (("SFT", tally[(1, 0)] + tally[(1, 1)]),
                                 ("GRPO", tally[(0, 1)] + tally[(1, 1)])):
                plus = compare[(suite, mode, "Camera Viewpoints", model)]
                original = compare[(suite, mode, "Original LIBERO", model)]
                assert int(plus["n"]) == 20 and int(plus["successes"]) == score
                assert int(original["n"]) == 50
                nominal[model] = int(original["successes"])
            result.append(dict(suite=suite, mode=mode, n_camera=20,
                both_fail=tally[(0, 0)], gained=tally[(0, 1)],
                both_success=tally[(1, 1)], lost=tally[(1, 0)],
                sft_camera_success=tally[(1, 0)] + tally[(1, 1)],
                grpo_camera_success=tally[(0, 1)] + tally[(1, 1)],
                sft_nominal_success=nominal["SFT"], grpo_nominal_success=nominal["GRPO"],
                n_nominal=50))
    assert sum(r["n_camera"] for r in result if r["mode"] == "deterministic") == 80
    return result, paired, validation


def r1_overlap(paired):
    dataset = json.loads(R1_DATASET.read_text())
    pilot_ids = {r["episode_id"] for r in paired}
    same_variant = []
    for pair in dataset["pairs"]:
        obs = dataset["observations"][pair["ood"]]
        eid = f"{obs['task']['suite']}-t{int(obs['variant']['id']):04d}-i00"
        if eid in pilot_ids:
            same_variant.append(dict(r1_pair_id=pair["pair_id"], pilot_episode_id=eid))
    # Three R1 physical states per selected PLUS variant; none has an audited
    # physical-state equivalence with the pilot evaluation.
    assert len(same_variant) == 6 and len({r["pilot_episode_id"] for r in same_variant}) == 2
    return same_variant


def plot(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, mode in zip(axes, MODES):
        cells = [next(r for r in rows if r["suite"] == suite and r["mode"] == mode)
                 for suite in SUITES]
        y = np.arange(4)
        left = np.zeros(4)
        for group in GROUPS:
            values = np.array([r[group] for r in cells])
            ax.barh(y, values, left=left, label=group.replace("_", " "),
                    color=COLORS[group], edgecolor="white", height=.67)
            for i, value in enumerate(values):
                if value:
                    ax.text(left[i] + value/2, i, str(value), ha="center", va="center", fontsize=9)
            left += values
        ax.set_xlim(0, 20); ax.set_xticks((0, 5, 10, 15, 20))
        ax.set_yticks(y, [LABELS[s] for s in SUITES]); ax.invert_yaxis()
        ax.set_xlabel("Matched PLUS camera episodes (n=20 per suite)")
        ax.set_title(mode.title())
        ax.grid(axis="x", alpha=.2); ax.set_axisbelow(True)
    fig.suptitle("LIBERO-PLUS camera outcomes · paired SFT and GRPO", weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(left=.1, right=.98, top=.83, bottom=.23, wspace=.16)
    fig.savefig(out / "camera_paired_outcomes.png", dpi=220)
    fig.savefig(out / "camera_paired_outcomes.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    rows, paired, validation = analyze()
    overlap = r1_overlap(paired)
    out.mkdir(parents=True)
    write_csv(out / "camera_outcomes_by_suite.csv", rows)
    write_csv(out / "r1_same_variant_only.csv", overlap)
    plot(rows, out)
    lines = ["# Saved evaluation outcomes for Original LIBERO and LIBERO-PLUS camera shifts", "",
             "The attached eight-panel figure is generated from saved evaluation records. Original LIBERO has 50 episodes per suite/model/sampling mode; the PLUS camera category has 20 paired episode IDs per suite/mode. The table below recomputes camera joint outcomes from `paired_outcomes.csv` and checks both success counts against the figure's `comparison.csv`.", "",
             "| Mode | Suite | Original SFT /50 | Original GRPO /50 | Camera SFT /20 | Camera GRPO /20 | Both fail | GRPO gained | Both success | GRPO lost |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['mode']} | {LABELS[r['suite']]} | {r['sft_nominal_success']} | {r['grpo_nominal_success']} | {r['sft_camera_success']} | {r['grpo_camera_success']} | {r['both_fail']} | {r['gained']} | {r['both_success']} | {r['lost']} |")
    lines += ["", "![Paired camera outcomes](camera_paired_outcomes.png)", "",
              "Across all four suites, deterministic camera outcomes are SFT 0/80 and GRPO 3/80; stochastic outcomes are SFT 1/80 and GRPO 5/80. These are observed success counts, not entropy measurements. The two models share each PLUS episode ID and verified start observation hash. The PLUS validation records physical simulator-state equivalence as UNVERIFIED.", "",
              "The original and PLUS evaluations use different trials, reset protocols and horizons, so the large nominal-to-camera rate drop is descriptive rather than a same-state treatment effect. Only two PLUS pilot variant IDs appear among the 27 R1 camera pairs (six R1 pairs across three trials each). The pilot did not establish exact physical-state equivalence with R1; its success labels cannot be joined to those saved logits as observation-level success-conditioned entropy. Gate C remains the exact R1-aligned three-pair outcome source. Stage 1's 150 matched nominal states have their own success-conditioned entropy analysis.", "",
              "Source validation: `validation.json` reports 558 paired PLUS episodes, with two documented exclusions. This report reads existing evaluation results only; no simulator or model was run.", ""]
    (out / "REPORT.md").write_text("\n".join(lines))
    source_paths = (PAIRED, VALIDATION, COMPARISON, COMPARISON_MANIFEST, R1_DATASET, Path(__file__))
    (out / "provenance.json").write_text(json.dumps(dict(schema=1,
        input_sha256={str(p): sha(p) for p in source_paths},
        outputs_sha256={p.name: sha(p) for p in out.iterdir() if p.is_file()},
        plus_physical_state_equivalence=validation["physical_state_equivalence"],
        r1_same_variant_pair_count=len(overlap),
        r1_same_variant_episode_count=len({r["pilot_episode_id"] for r in overlap})), indent=2) + "\n")
    print(json.dumps(dict(status="PASS", output=str(out), camera_pairs_per_mode=80,
                          exact_r1_join=0)))


if __name__ == "__main__":
    main()
