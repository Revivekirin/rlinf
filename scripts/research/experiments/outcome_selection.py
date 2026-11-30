"""Freeze a bounded closed-loop plan from verified open-loop evidence."""

import csv
import math
from pathlib import Path

import numpy as np

from scripts.common.integrity import sha
from scripts.research.core.r1 import sealed_files
from scripts.research.experiments.module_rollback import hash_object
from scripts.research.models.checkpoint import read_json


def select(rows, leaves):
    rows = [row for row in rows if row["alpha"] == 0 and row["effective_relative_l2"] > 0
            and row["effective_changed"] > 0 and row["owner_forward_observed"]
            and leaves[row["group"]]["status"] == "READY"]
    regions = {
        "DINOv2": lambda row: row["region"] == "vision.dinov2",
        "SigLIP": lambda row: row["region"] == "vision.siglip",
        "projector": lambda row: row["region"] == "projector",
        "transformer attention": lambda row: ".self_attn." in row["group"] and row["region"] == "transformer",
        "transformer MLP": lambda row: ".mlp." in row["group"] and row["region"] == "transformer",
        "LM embedding/final norm": lambda row: row["region"] == "language_model",
        "LM output": lambda row: row["region"] == "action.logits",
    }

    def contrast(row):
        return abs(row["ood_action_rms"] - row["id_action_rms"])

    chosen = []
    for label, matches in regions.items():
        pool = [row for row in rows if matches(row) and row["pair_response_rms"] > 0]
        if not pool:
            raise ValueError(f"No effective R2-A candidate for {label}")
        ranks = {row["group"]: 0 for row in pool}
        for score in (lambda row: row["pair_response_rms"], contrast,
                      lambda row: row["pair_response_rms"] / row["effective_relative_l2"]):
            for index, row in enumerate(sorted(pool, key=lambda row: (-score(row), row["group"]))):
                ranks[row["group"]] += index
        best = min(pool, key=lambda row: (ranks[row["group"]], row["group"]))
        chosen.append(dict(best, category=label, criterion="within-region rank sum"))
    used = {row["group"] for row in chosen}
    controls = [row for row in rows if row["group"] not in used]
    best = min(controls, key=lambda row: (row["pair_response_rms"], contrast(row), row["group"]))
    chosen.append(dict(best, category="low-response control", criterion="minimum paired response among effective edits"))
    return chosen


def evidence(a, summary):
    manifest = read_json(a / "manifest.json")
    experiment = manifest["experiment"]
    leaves = experiment["inventory"]["leaves"]
    status = read_json(summary / "validation.json")
    if (manifest["mode"] != "full" or len(leaves) != 661 or
            (status["status"], status["verified_units"], status["verified_groups"], status["remaining_units"])
            != ("FULL_PASS", 1983, 661, [])):
        raise ValueError("Missing verified full R2-A sweep")
    rows = []
    numeric = ("alpha", "effective_relative_l2", "effective_l2", "id_action_rms",
               "ood_action_rms", "pair_response_rms")
    with (summary / "group-alpha.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            rows.append({**{key: float(row[key] or 0) for key in numeric},
                         **{key: row[key] for key in ("group", "region", "unit_id")},
                         "effective_changed": int(row["effective_changed"]),
                         "owner_forward_observed": row["owner_forward_observed"] == "True"})
    keys = {(row["group"], row["alpha"]) for row in rows}
    if len(rows) != 1983 or keys != {(key, alpha) for key in leaves for alpha in (0, .5, 1)}:
        raise ValueError("Incomplete R2-A summary grid")
    if len(list((a / "units").iterdir())) != 1983:
        raise ValueError("Incomplete R2-A unit inventory")

    # Authenticate all alpha=0 measurement rows used for selection against their unit seals.
    for row in rows:
        if row["alpha"] != 0:
            continue
        directory = a / "units" / row["unit_id"]
        unit = read_json(directory / "status.json")
        measured = directory / "measurements.json"
        if (unit["status"] != "PASS" or hash_object(unit["unit"]) != row["unit_id"]
                or unit["unit"]["group"] != row["group"] or unit["unit"]["alpha"] != 0
                or sha(measured) != unit["evidence_sha256"]["measurements.json"]):
            raise ValueError("Selection input differs from the R2-A unit seal")
        data = read_json(measured)
        expected_region = leaves[row["group"]]["region"]
        expected_region = "transformer" if expected_region.startswith("transformer.") else expected_region
        if row["region"] != expected_region:
            raise ValueError("R2-A summary region differs from the audited inventory")
        for key in ("effective_l2", "effective_relative_l2", "effective_changed"):
            if row[key] != (data["weights"][key] or 0):
                raise ValueError(f"R2-A weight summary differs: {key}")
        if row["owner_forward_observed"] != (row["group"] in data["owner_forward_observed"]):
            raise ValueError("R2-A owner execution flag differs")
        pairs = data["pairs"]
        if len(pairs) != 27:
            raise ValueError("Incomplete R2-A pair metrics")
        values = {
            "pair_response_rms": [p["camera_response_delta"] for p in pairs],
            "id_action_rms": [data["observations"][p["id"]]["direct"]["action_delta_ood_minus_id"] for p in pairs],
            "ood_action_rms": [data["observations"][p["ood"]]["direct"]["action_delta_ood_minus_id"] for p in pairs],
        }
        for key, value in values.items():
            if not math.isclose(row[key], float(np.sqrt(np.mean(np.square(value)))), rel_tol=1e-12):
                raise ValueError(f"R2-A paired summary differs: {key}")
    return experiment, select(rows, leaves), {
        "r2a_run": a.name, "manifest_sha256": sha(a / "manifest.json"),
        "verified_result_sha256": sha(summary / "validation.json"),
        "summary_sha256": sha(summary / "group-alpha.csv"),
        "selector_sha256": sha(Path(__file__)),
    }


def cases(dataset, candidates, phase, config):
    pairs = [p for p in dataset["pairs"] if dataset["observations"][p["ood"]]["trial"] == config["diagnostic_trial"]]
    chosen = {}
    for pair in sorted(pairs, key=lambda p: p["pair_id"]):
        obs = dataset["observations"][pair["ood"]]
        suite = obs["task"]["suite"]
        if suite not in chosen or obs["variant"]["difficulty_level"] > dataset["observations"][chosen[suite]["ood"]]["variant"]["difficulty_level"]:
            chosen[suite] = pair
    if len(chosen) != 3:
        raise ValueError("Diagnostic plan requires three distinct original tasks")
    groups = candidates if phase == "diagnostic" else candidates[:1]
    conditions = [{"policy": "sft", "group": None, "alpha": None, "label": "sft"},
                  {"policy": "grpo", "group": None, "alpha": None, "label": "grpo"}]
    conditions.extend({"policy": "grpo", "group": c["group"], "alpha": config["alpha"],
                       "label": c["group"]} for c in groups)
    if phase == "smoke":
        conditions.extend([
            {"policy": "grpo", "group": groups[0]["group"], "alpha": 1.0, "label": "alpha1"},
            {"policy": "grpo", "group": None, "alpha": None, "label": "grpo_repeat"},
        ])
    result = {}
    chosen = list(chosen.values()) if phase == "diagnostic" else [chosen["libero_goal"]]
    for pair in chosen:
        for view in ("id", "ood"):
            obs = dataset["observations"][pair[view]]
            for condition in conditions:
                row = {"pair_id": pair["pair_id"], "view": view, "observation": obs, "condition": condition,
                       "pair_severity": dataset["observations"][pair["ood"]]["variant"]["difficulty_level"],
                       "seed": config["policy_seed"], "horizon": config[f"{phase}_horizon"]}
                result[hash_object(row)] = row
    return result
