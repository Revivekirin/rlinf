"""CPU-only, saved-artifact camera functional sensitivity analysis.

Reproduces Stage 1 strata and analyzes sealed R1 same-state camera pairs.
No policy, simulator, checkpoint, or GPU code is imported.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from scripts.common.action_schema import DIMENSIONS, decode, prepared_gripper, token_values
from scripts.research.data.camera_pairs import load_arrays
from action_space_core import softmax, wasserstein1

TEMPS = (0.8, 1.0, 1.2, 1.6, 2.0)
EPS = 1e-12
MODELS = ("sft", "grpo")
FEATURES = ("vision", "projector", "transformer.0", "transformer.16", "transformer.31")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(clean(value), indent=2, sort_keys=True, allow_nan=False) + "\n")


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return value


def csv_read(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def csv_write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        return
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(clean(rows))


def mean(rows, key):
    return float(np.mean([float(r[key]) for r in rows]))


def stage1(analysis, out):
    rows = csv_read(analysis / "episodes.csv")
    published = read(analysis / "metrics.json")
    check(len(rows) == 600 and published["observations"] == 3000, "Stage 1 count mismatch")
    fields = ("entropy_sft", "entropy_grpo", "top1_sft", "top1_grpo", "delta_entropy",
              "delta_top1", "js", "greedy_disagreement")
    states = collections.defaultdict(list)
    for row in rows:
        states[(row["temperature"], row["episode_id"])].append(row)
    check(len(states) == 300 and all(len(v) == 2 and {x["origin"] for x in v} == set(MODELS)
                                   for v in states.values()), "Stage 1 source pairing mismatch")
    paired = []
    for (temperature, episode_id), pair in sorted(states.items()):
        check(len({r["outcome"] for r in pair}) == 1, "Outcome disagreement within state")
        paired.append(dict(temperature=float(temperature), initial_state=episode_id,
                           outcome=pair[0]["outcome"], suite=pair[0]["suite"], task_id=pair[0]["task_id"],
                           **{k:mean(pair, k) for k in fields}))
    outcomes, sources, interactions = [], [], []
    for t in (1.0, 1.6):
        all_t = [r for r in rows if float(r["temperature"]) == t]
        check(abs(mean(all_t, "delta_entropy") - published["overall"][str(t)]["mean_delta_entropy"]) < 1e-12,
              "Stage 1 overall regression mismatch")
        for outcome in ("both_success", "gained", "both_fail", "lost"):
            group = [r for r in paired if r["temperature"] == t and r["outcome"] == outcome]
            old = next(r for r in csv_read(analysis / "outcomes.csv") if r["temperature"] == str(t)
                       and r["outcome"] == outcome and r["origin"] == "all")
            check(len(group) * 2 == int(old["source_episodes"]), "Outcome denominator mismatch")
            check(abs(mean(group, "delta_entropy") - float(old["mean_delta_entropy"])) < 1e-12,
                  "Outcome regression mismatch")
            outcomes.append(dict(temperature=t, outcome=outcome, initial_states=len(group),
                                 source_episodes=2 * len(group), **{k:mean(group, k) for k in fields}))
        for origin in MODELS:
            group = [r for r in all_t if r["origin"] == origin]
            sources.append(dict(temperature=t, origin=origin, source_episodes=len(group),
                                **{k:mean(group, k) for k in fields}))
            for outcome in ("both_success", "gained", "both_fail", "lost"):
                subset = [r for r in group if r["outcome"] == outcome]
                interactions.append(dict(temperature=t, origin=origin, outcome=outcome,
                                         initial_states=len(subset), **{k:mean(subset, k) for k in fields}))
    csv_write(out / "stage1/initial_states.csv", paired)
    csv_write(out / "stage1/outcome_summary.csv", outcomes)
    csv_write(out / "stage1/source_summary.csv", sources)
    csv_write(out / "stage1/outcome_source_summary.csv", interactions)
    return outcomes, sources, interactions


def audit(r1, stage1_root, out):
    status = read(r1 / "status.json")
    dataset = read(r1 / "dataset.json")
    captures = read(r1 / "captures.json")
    pairs = dataset["pairs"]
    observations = dataset["observations"]
    check(status["status"] == "PASS" and set(status["gates"].values()) == {"PASS"}, "R1 status failed")
    check(len(pairs) == 27 and len(observations) == 36, "R1 pair/observation count")
    check(set(captures["policies"]) == set(MODELS), "R1 policies")
    for name in ("dataset.json", "captures.json", "comparisons.json"):
        check(digest(r1 / name) == status["evidence_sha256"][name], "R1 source hash: " + name)
    manifests = {m: read(stage1_root / "workers" / m / "manifest.json") for m in MODELS}
    check(manifests["sft"]["action_norm_stats"] == manifests["grpo"]["action_norm_stats"],
          "Action normalization differs between checkpoints")
    check(all(manifests[m]["bins"] == 256 and manifests[m]["token_start"] == 31744 for m in MODELS),
          "Action-bin contract changed")
    check(all(captures["checkpoints"][m]["revision"] == read(stage1_root / "analysis/metrics.json")
              ["model_revisions"][m] for m in MODELS), "Checkpoint revisions differ from Stage 1")
    norm = token_values(manifests["sft"])
    support = decode(np.broadcast_to(norm[:, None], (256, 7)), manifests["sft"]["action_norm_stats"]).T
    pair_views = collections.defaultdict(list)
    for pair in pairs:
        a, b = observations[pair["id"]], observations[pair["ood"]]
        check(a["camera_id"] == "canonical" and b["camera_id"] != "canonical" and
              a["state_id"] == b["state_id"] and a["task"] == b["task"] and
              a["language"] == b["language"] and a["controller"] == b["controller"] and
              a["camera"] != b["camera"], "R1 pair metadata mismatch")
        for key in a["data"]["arrays"]:
            if key.startswith("state_") or key == "proprio_policy":
                check(a["data"]["arrays"][key]["sha256"] == b["data"]["arrays"][key]["sha256"],
                      "R1 physical state/proprio mismatch")
        check(a["data"]["arrays"]["main_image_policy"]["sha256"] !=
              b["data"]["arrays"]["main_image_policy"]["sha256"], "Camera RGB unchanged")
        pair_views[a["state_id"]].append(pair)
    check(len(pair_views) == 9 and all(len(v) == 3 for v in pair_views.values()), "R1 state hierarchy")
    check(len({(x["task"]["suite"], x["task"]["original_id"]) for x in observations.values()}) == 3,
          "R1 original task hierarchy")
    for model in MODELS:
        check(set(captures["policies"][model]) == set(observations), "Missing or duplicate capture")
        for obs_id, entry in captures["policies"][model].items():
            check(entry["observation_id"] == obs_id, "Capture ID mismatch")
            spec = entry["data"]["arrays"]
            check(spec["action.logits"]["shape"] == [56, 256] and
                  spec["actions"]["shape"] == [8, 7] and spec["action_tokens"]["shape"] == [8, 7],
                  "R1 logit/action shapes")
            hook = next(h for h in entry["hooks"] if h["selector"] == "action.logits")
            check(hook["token_boundaries"]["vocabulary"] == [31744, 32000] and
                  hook["token_boundaries"]["action_sequence"][1] -
                  hook["token_boundaries"]["action_sequence"][0] == 56,
                  "R1 support/slot ordering")
            check(digest(r1 / entry["data"]["file"]) == entry["data"]["sha256"], "Capture file hash")
    result = dict(status="VERIFIED", source_status="VERIFIED", physical_pairs="VERIFIED",
                  checkpoint_identity="VERIFIED", raw_logits="VERIFIED: unscaled LM head action slice",
                  action_bin_mapping="VERIFIED: Stage 1 native contract and R1 greedy-token regression",
                  action_normalization="VERIFIED: shared Stage 1 q01/q99 and mask",
                  temperatures="DERIVED: offline z/T softmax", expected_action="DERIVED",
                  measured_motion="UNAVAILABLE", FTM_FLA_captures="UNAVAILABLE",
                  n_states=9, n_pairs=27, n_tasks=3, n_views=36, n_captures_per_model=36,
                  feature_tensors=list(FEATURES), stage1_figure_copy="PARTIAL: unrelated missing figures",
                  notes="R1 and Stage 1 observation banks are distinct; R1 original tasks include Object, not Long.")
    save(out / "integrity_audit.json", result)
    return dataset, captures, manifests["sft"], support, norm, pair_views


def distribution(z, t, support, normalized):
    p = softmax(z, t)
    lp = np.log(p)
    h = -(p * lp).sum(-1)
    top = np.partition(p, -2, axis=-1)[..., -2:]
    ztop = np.partition(z, -2, axis=-1)[..., -2:]
    x = np.broadcast_to(support[None, :, :], (8, 7, 256))
    xn = np.broadcast_to(normalized[None, None, :], (8, 7, 256))
    mu = np.sum(p * x, -1)
    mun = np.sum(p * xn, -1)
    var = np.sum(p * (x - mu[..., None]) ** 2, -1)
    vn = np.sum(p * (xn - mun[..., None]) ** 2, -1)
    pp = np.sum(p * p, -1)
    trace = (1 - pp) / t
    frob = np.sqrt(np.maximum(0, pp - 2 * np.sum(p ** 3, -1) + pp ** 2)) / t
    # Matrix-free symmetric power iteration, with residual recorded as an accuracy diagnostic.
    v = np.zeros_like(p)
    v[..., 0] = 1
    v[..., 1] = -1
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    for _ in range(128):
        mv = (p * v - p * np.sum(p * v, -1, keepdims=True)) / t
        v = mv / np.maximum(np.linalg.norm(mv, axis=-1, keepdims=True), EPS)
    mv = (p * v - p * np.sum(p * v, -1, keepdims=True)) / t
    spectral = np.sum(v * mv, -1)
    residual = np.linalg.norm(mv - spectral[..., None] * v, axis=-1)
    grad = p * (x - mu[..., None]) / t
    gradn = p * (xn - mun[..., None]) / t
    return dict(p=p, h=h, top1=p.max(-1), top1_margin=top.max(-1) - top.min(-1),
                logit_margin=ztop.max(-1) - ztop.min(-1), argmax=p.argmax(-1), mu=mu, mun=mun,
                var=var, varn=vn, trace=trace, frob=frob, spectral=spectral, residual=residual,
                grad=grad, gradn=gradn)


def pair_arrays(zc, zu, pc, pu, dc, du, x, norm, t):
    p, q = pc["p"], pu["p"]
    m = .5 * (p + q)
    js = .5 * (np.sum(p * (np.log(p) - np.log(m)), -1) +
                 np.sum(q * (np.log(q) - np.log(m)), -1))
    check(np.all(js >= -1e-10) and np.all(js <= math.log(2) + 1e-10), "JS bound")
    zc0 = zc - zc.mean(-1, keepdims=True)
    zu0 = zu - zu.mean(-1, keepdims=True)
    dz = zu0 - zc0
    zn = np.linalg.norm(zc0, axis=-1)
    un = np.linalg.norm(zu0, axis=-1)
    dz_norm = np.linalg.norm(dz, axis=-1)
    cos = 1 - np.sum(zc0 * zu0, -1) / np.maximum(zn * un, EPS)
    xs = np.broadcast_to(x[None, :, :], p.shape)
    xn = np.broadcast_to(norm[None, None, :], p.shape)
    w = wasserstein1(p, q, xs)
    wn = wasserstein1(p, q, xn)
    gd = du - dc
    pred = np.sum(pc["grad"] * (zu - zc), -1)
    actual = pu["mu"] - pc["mu"]
    return dict(js=js, dh=pu["h"] - pc["h"], abs_dh=np.abs(pu["h"] - pc["h"]),
                probability_l2=np.linalg.norm(q-p,axis=-1),
                entropy_ratio=(pu["h"] + EPS) / (pc["h"] + EPS),
                delta_top1=pu["top1"] - pc["top1"], abs_delta_top1=np.abs(pu["top1"] - pc["top1"]),
                greedy_disagreement=(pc["argmax"] != pu["argmax"]).astype(float),
                bin_displacement=np.abs(pc["argmax"] - pu["argmax"]),
                centered_logit_l2=dz_norm, centered_logit_rms=np.sqrt(np.mean(dz ** 2, -1)),
                centered_logit_relative=dz_norm / np.maximum(zn, EPS),
                centered_logit_cosine_distance=cos, centered_canonical_norm=zn,
                centered_perturbed_norm=un, mu_signed=actual, mu_abs=np.abs(actual),
                mu_normalized_abs=np.abs(pu["mun"] - pc["mun"]),
                variance_delta=pu["var"] - pc["var"], variance_abs_delta=np.abs(pu["var"] - pc["var"]),
                variance_ratio=(pu["var"] + EPS) / (pc["var"] + EPS),
                w1=w, w1_normalized=wn, greedy_signed=gd, greedy_abs=np.abs(gd),
                prediction=pred, prediction_error=pred - actual,
                prediction_abs_error=np.abs(pred - actual),
                prediction_sign_agree=(np.sign(pred) == np.sign(actual)).astype(float))


def feature_metrics(canonical, perturbed):
    rows = []
    for name in FEATURES:
        a = canonical[name].astype(np.float64)
        b = perturbed[name].astype(np.float64)
        check(a.shape == b.shape and a.ndim == 3 and a.shape[0] == 1, "Feature shape mismatch")
        a = a[0]
        b = b[0]
        delta = b - a
        an = np.linalg.norm(a)
        bn = np.linalg.norm(b)
        diff = np.linalg.norm(delta)
        rows.append(dict(feature=name, tokens=a.shape[0], channels=a.shape[1],
                         relative_fro=diff / max(an, EPS), rms=float(np.sqrt(np.mean(delta ** 2))),
                         cosine_distance=1 - float(np.sum(a * b)) / max(an * bn, EPS),
                         canonical_norm=an, perturbed_norm=bn, difference_norm=diff,
                         token_rms_mean=float(np.mean(np.sqrt(np.mean(delta ** 2, -1)))),
                         token_rms_max=float(np.max(np.sqrt(np.mean(delta ** 2, -1)))),
                         channel_rms_mean=float(np.mean(np.sqrt(np.mean(delta ** 2, 0)))),
                         channel_rms_max=float(np.max(np.sqrt(np.mean(delta ** 2, 0))))))
    return rows


def summarize_numeric(rows, keys, prefix=()):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in prefix)].append(row)
    result = []
    for group, rr in sorted(groups.items()):
        base = dict(zip(prefix, group))
        base["n"] = len(rr)
        for key in keys:
            values = np.array([float(r[key]) for r in rr])
            base[key + "_mean"] = float(values.mean())
            base[key + "_median"] = float(np.median(values))
            base[key + "_min"] = float(values.min())
            base[key + "_max"] = float(values.max())
            base[key + "_positive"] = int(np.sum(values > 0))
        result.append(base)
    return result


def analyze(r1, dataset, captures, support, norm, pair_views, out):
    observations = dataset["observations"]
    slot_rows, pair_rows, feature_rows, geometry_rows, local_rows = [], [], [], [], []
    probability_cache = {}
    for state_id, state_pairs in sorted(pair_views.items()):
        ids = [state_pairs[0]["id"]] + [p["ood"] for p in state_pairs]
        for model in MODELS:
            arrays = {oid: load_arrays(r1, captures["policies"][model][oid]["data"]) for oid in ids}
            for oid, a in arrays.items():
                z = a["action.logits"]
                check(z.shape == (56, 256) and a["actions"].shape == (8, 7), "Loaded capture shape")
                check(np.array_equal(z.argmax(-1).reshape(8, 7) + 31744, a["action_tokens"]),
                      "R1 saved greedy token mismatch")
                expected = decode(norm[z.argmax(-1)].reshape(8, 7), read_stage1_stats())
                check(np.allclose(expected, a["actions"], atol=1e-10, rtol=0),
                      "R1 action decode mismatch")
            for pair in state_pairs:
                c, u = arrays[pair["id"]], arrays[pair["ood"]]
                base = dict(pair_id=pair["pair_id"], state_id=state_id, model=model,
                            suite=observations[pair["id"]]["task"]["suite"],
                            task_id=observations[pair["id"]]["task"]["original_id"],
                            camera_id=observations[pair["ood"]]["camera_id"],
                            severity=pair.get("variant", {}).get("difficulty_level"))
                for row in feature_metrics(c, u):
                    feature_rows.append(dict(base, **row))
                zc, zu = c["action.logits"].reshape(8, 7, 256), u["action.logits"].reshape(8, 7, 256)
                for t in TEMPS:
                    pc, pu = distribution(zc, t, support, norm), distribution(zu, t, support, norm)
                    v = pair_arrays(zc, zu, pc, pu, c["actions"], u["actions"], support, norm, t)
                    row = dict(base, temperature=t, **{k:float(np.mean(v[k])) for k in
                        ("js", "dh", "abs_dh", "probability_l2", "delta_top1", "abs_delta_top1", "greedy_disagreement",
                         "bin_displacement", "centered_logit_l2", "centered_logit_rms", "centered_logit_relative",
                         "centered_logit_cosine_distance", "mu_abs", "mu_normalized_abs", "w1",
                         "variance_delta", "variance_abs_delta", "variance_ratio",
                         "w1_normalized", "prediction_abs_error", "prediction_sign_agree")})
                    row["canonical_entropy"] = float(np.mean(pc["h"]))
                    row["perturbed_entropy"] = float(np.mean(pu["h"]))
                    row["action_gradient_norm"] = float(np.mean(np.linalg.norm(pc["grad"],axis=-1)))
                    row["jacobian_spectral"] = float(np.mean(pc["spectral"]))
                    for d, label in enumerate(DIMENSIONS):
                        row["mu_abs_" + label] = float(np.mean(v["mu_abs"][:, d]))
                        row["w1_" + label] = float(np.mean(v["w1"][:, d]))
                        row["greedy_abs_" + label] = float(np.mean(v["greedy_abs"][:, d]))
                    row["greedy_translation_l2"] = float(np.mean(np.linalg.norm((u["actions"]-c["actions"])[:, :3], axis=-1)))
                    row["greedy_rotation_l2"] = float(np.mean(np.linalg.norm((u["actions"]-c["actions"])[:, 3:6], axis=-1)))
                    row["greedy_gripper_abs"] = float(np.mean(np.abs((u["actions"]-c["actions"])[:, 6])))
                    row["gripper_command_disagreement"] = float(np.mean(prepared_gripper(u["actions"][:, 6]) !=
                                                                         prepared_gripper(c["actions"][:, 6])))
                    pair_rows.append(row)
                    for chunk, dim in np.ndindex(8, 7):
                        sr = dict(base, temperature=t, chunk=chunk, dimension=DIMENSIONS[dim],
                                  canonical_entropy=float(pc["h"][chunk, dim]),
                                  perturbed_entropy=float(pu["h"][chunk, dim]),
                                  canonical_top1=float(pc["top1"][chunk, dim]),
                                  perturbed_top1=float(pu["top1"][chunk, dim]),
                                  canonical_logit_margin=float(pc["logit_margin"][chunk, dim]),
                                  perturbed_logit_margin=float(pu["logit_margin"][chunk, dim]),
                                  canonical_probability_margin=float(pc["top1_margin"][chunk, dim]),
                                  perturbed_probability_margin=float(pu["top1_margin"][chunk, dim]),
                                  canonical_variance=float(pc["var"][chunk, dim]),
                                  perturbed_variance=float(pu["var"][chunk, dim]),
                                  canonical_std=float(np.sqrt(pc["var"][chunk, dim])),
                                  perturbed_std=float(np.sqrt(pu["var"][chunk, dim])))
                        sr.update({k:float(value[chunk, dim]) for k, value in v.items() if isinstance(value, np.ndarray)
                                   and value.shape == (8, 7)})
                        slot_rows.append(sr)
                        lg = dict(base, temperature=t, chunk=chunk, dimension=DIMENSIONS[dim],
                                  predicted_delta_mu=float(v["prediction"][chunk, dim]),
                                  actual_delta_mu=float(v["mu_signed"][chunk, dim]),
                                  signed_error=float(v["prediction_error"][chunk, dim]),
                                  absolute_error=float(v["prediction_abs_error"][chunk, dim]),
                                  sign_agreement=bool(v["prediction_sign_agree"][chunk, dim]))
                        local_rows.append(lg)
                    for view, obs_id, dist in (("canonical", pair["id"], pc), ("perturbed", pair["ood"], pu)):
                        if (model, obs_id, t) in probability_cache:
                            continue
                        probability_cache[(model, obs_id, t)] = True
                        for chunk, dim in np.ndindex(8, 7):
                            geometry_rows.append(dict(model=model, observation_id=obs_id, state_id=state_id,
                                suite=base["suite"], temperature=t, view=view, chunk=chunk,
                                dimension=DIMENSIONS[dim], entropy=float(dist["h"][chunk, dim]),
                                jacobian_spectral=float(dist["spectral"][chunk, dim]),
                                jacobian_residual=float(dist["residual"][chunk, dim]),
                                jacobian_trace=float(dist["trace"][chunk, dim]),
                                jacobian_frobenius=float(dist["frob"][chunk, dim]),
                                action_gradient_norm=float(np.linalg.norm(dist["grad"][chunk, dim])),
                                canonical_expected_action=float(dist["mu"][chunk, dim])) )
        print("Analyzed state", state_id, flush=True)
    csv_write(out / "metrics/slot_metrics.csv", slot_rows)
    csv_write(out / "metrics/pair_metrics.csv", pair_rows)
    csv_write(out / "metrics/representation_metrics.csv", feature_rows)
    csv_write(out / "metrics/softmax_geometry.csv", geometry_rows)
    csv_write(out / "metrics/local_action_prediction.csv", local_rows)
    return slot_rows, pair_rows, feature_rows, geometry_rows, local_rows


_STATS = None


def read_stage1_stats():
    check(_STATS is not None, "Uninitialized action statistics")
    return _STATS


def aggregate(pair_rows, feature_rows, slot_rows, out):
    keys = ("js", "abs_dh", "probability_l2", "centered_logit_l2", "greedy_disagreement", "mu_normalized_abs",
            "w1_normalized", "variance_abs_delta", "canonical_entropy", "perturbed_entropy",
            "action_gradient_norm", "jacobian_spectral",
            "greedy_translation_l2", "greedy_rotation_l2", "greedy_gripper_abs")
    state_rows = []
    for (t, model, state), rows in sorted(groupby(pair_rows, ("temperature", "model", "state_id")).items()):
        state_rows.append(dict(temperature=t, model=model, state_id=state, suite=rows[0]["suite"],
                               task_id=rows[0]["task_id"], n_pairs=len(rows),
                               **{k:mean(rows, k) for k in keys}))
    comp = []
    for (t, state), rows in sorted(groupby(state_rows, ("temperature", "state_id")).items()):
        by = {r["model"]:r for r in rows}
        check(set(by) == set(MODELS), "Unpaired state-level model")
        comp.append(dict(temperature=t, state_id=state, suite=rows[0]["suite"], task_id=rows[0]["task_id"],
                         **{"delta_" + k:by["grpo"][k]-by["sft"][k] for k in keys}))
    task = summarize_numeric(state_rows, keys, ("temperature", "model", "suite", "task_id"))
    feature_comp=[]
    for (feature, state), rows in sorted(groupby(feature_rows, ("feature", "state_id")).items()):
        by=collections.defaultdict(list)
        for r in rows: by[r["model"]].append(r)
        feature_comp.append(dict(feature=feature,state_id=state,suite=rows[0]["suite"],
                                 sft_relative_fro=mean(by["sft"],"relative_fro"),
                                 grpo_relative_fro=mean(by["grpo"],"relative_fro"),
                                 delta_relative_fro=mean(by["grpo"],"relative_fro")-mean(by["sft"],"relative_fro")))
    feature_by_pair={(r["pair_id"],r["model"]):r for r in feature_rows if r["feature"] == "vision"}
    gains=[]
    for row in pair_rows:
        if row["temperature"] != 1.0: continue
        f=feature_by_pair[(row["pair_id"],row["model"])]
        denom=f["difference_norm"]
        gains.append(dict(pair_id=row["pair_id"],state_id=row["state_id"],model=row["model"],
                          feature="vision",feature_difference_norm=denom,
                          centered_logit_l2_mean=row["centered_logit_l2"],
                          normalized_expected_action_abs_mean=row["mu_normalized_abs"],
                          feature_to_logit_gain=row["centered_logit_l2"]/max(denom,EPS),
                          logit_to_probability_gain=row["probability_l2"]/max(row["centered_logit_l2"],EPS),
                          probability_difference_l2_mean=row["probability_l2"],
                          feature_to_action_gain=row["mu_normalized_abs"]/max(denom,EPS),
                          near_zero_denominator=denom<EPS or row["centered_logit_l2"]<EPS))
    csv_write(out/"metrics/state_metrics.csv",state_rows)
    csv_write(out/"metrics/task_metrics.csv",task)
    csv_write(out/"metrics/model_comparison.csv",comp)
    loo=[]
    for t in TEMPS:
        rr=[r for r in comp if r["temperature"]==t]
        for state in sorted({r["state_id"] for r in rr}):
            subset=[r for r in rr if r["state_id"]!=state]
            loo.append(dict(temperature=t,excluded_type="state",excluded=state,n_states=len(subset),
                            **{k:mean(subset,"delta_"+k) for k in keys}))
        for suite,task_id in sorted({(r["suite"],r["task_id"]) for r in rr}):
            subset=[r for r in rr if (r["suite"],r["task_id"])!=(suite,task_id)]
            loo.append(dict(temperature=t,excluded_type="task",excluded=f"{suite}:{task_id}",n_states=len(subset),
                            **{k:mean(subset,"delta_"+k) for k in keys}))
    csv_write(out/"metrics/leave_one_out.csv",loo)
    csv_write(out/"metrics/feature_state_comparison.csv",feature_comp)
    csv_write(out/"metrics/finite_difference_gains.csv",gains)
    csv_write(out/"metrics/temperature_sweep.csv",summarize_numeric(state_rows,keys,("temperature","model")))
    return state_rows,comp,feature_comp


def groupby(rows, keys):
    result=collections.defaultdict(list)
    for row in rows: result[tuple(row[k] for k in keys)].append(row)
    return result


def entropy_matched(r1, dataset, captures, support, norm, out):
    """Fit one temperature per policy on canonical views, then hold it fixed."""
    ids=sorted(oid for oid,r in dataset["observations"].items() if r["camera_id"]=="canonical")
    logits={}
    for model in MODELS:
        logits[model]=np.stack([load_arrays(r1,captures["policies"][model][oid]["data"])
                                ["action.logits"] for oid in ids])
    def h(model,t):
        p=softmax(logits[model],t)
        return float(np.mean(-np.sum(p*np.log(p),axis=-1)))
    baseline={model:h(model,1.0) for model in MODELS}
    target=float(np.mean(list(baseline.values())))
    bounds=(0.25,5.0)
    fitted={}
    for model in MODELS:
        check(h(model,bounds[0])<target<h(model,bounds[1]),"Entropy target outside temperature bounds")
        lo,hi=bounds
        for _ in range(48):
            mid=(lo+hi)/2
            if h(model,mid)<target: lo=mid
            else: hi=mid
        fitted[model]=(lo+hi)/2
    rows=[]
    for pair in dataset["pairs"]:
        for model in MODELS:
            a=load_arrays(r1,captures["policies"][model][pair["id"]]["data"])["action.logits"]
            b=load_arrays(r1,captures["policies"][model][pair["ood"]]["data"])["action.logits"]
            p,q=softmax(a,fitted[model]),softmax(b,fitted[model])
            m=.5*(p+q)
            js=.5*np.sum(p*(np.log(p)-np.log(m))+q*(np.log(q)-np.log(m)),-1)
            x=np.broadcast_to(norm[None,:],p.shape)
            mu=np.sum(p*x,-1); mu2=np.sum(q*x,-1)
            state=dataset["observations"][pair["id"]]["state_id"]
            rows.append(dict(pair_id=pair["pair_id"],state_id=state,model=model,
                             temperature=fitted[model],canonical_entropy=float(np.mean(-np.sum(p*np.log(p),-1))),
                             perturbed_entropy=float(np.mean(-np.sum(q*np.log(q),-1))),
                             js=float(np.mean(js)),mu_normalized_abs=float(np.mean(np.abs(mu2-mu))),
                             w1_normalized=float(np.mean(wasserstein1(p,q,x)))))
    csv_write(out/"metrics/entropy_matched_pairs.csv",rows)
    state=[]
    for (state_id,model),rr in sorted(groupby(rows,("state_id","model")).items()):
        state.append(dict(state_id=state_id,model=model,**{k:mean(rr,k) for k in
                          ("js","mu_normalized_abs","w1_normalized")}))
    csv_write(out/"metrics/entropy_matched_states.csv",state)
    comparison=[]
    for (state_id,),rr in sorted(groupby(state,("state_id",)).items()):
        by={r["model"]:r for r in rr}
        comparison.append(dict(state_id=state_id,**{"delta_"+k:by["grpo"][k]-by["sft"][k]
                          for k in ("js","mu_normalized_abs","w1_normalized")}))
    result=dict(target=target,baseline_entropy=baseline,fitted_temperature=fitted,
                achieved_entropy={model:h(model,fitted[model]) for model in MODELS},
                bounds=list(bounds),state_level_delta={k:dict(mean=mean(comparison,"delta_"+k),
                    positive_states=sum(r["delta_"+k]>0 for r in comparison)) for k in
                    ("js","mu_normalized_abs","w1_normalized")})
    save(out/"metrics/entropy_matched_summary.json",result)
    return result


def existing_closed_loop_evidence(r1_dataset, out):
    """Audit already completed R2-B outcomes without running any policy."""
    run=ROOT/"outputs/research/R2B/r2b-independent-20261130T055801Z-3655414"
    validation=ROOT/"outputs/research/R2B/r2b-independent-summary-20261130/validation.json"
    report_path=ROOT/"reports/research/R2/REPORT.md"
    sealed=read(validation)
    check(sealed["status"]=="HELDOUT_PASS" and sealed["episodes"]==144,
          "R2-B independent validation mismatch")
    paths=sorted((run/"episodes").glob("*/status.json"))
    check(len(paths)==144,"R2-B independent episode files missing")
    rows=[read(p) for p in paths]
    check(all(r["status"]=="PASS" and type(r["success"]) is bool for r in rows),
          "Invalid R2-B episode outcome")
    counts=collections.defaultdict(lambda:[0,0])
    state_ids=set()
    camera_ids=set()
    for row in rows:
        case=row["case"]
        label=case["condition"]["label"]
        view=case["view"]
        counts[(label,view)][0]+=1
        counts[(label,view)][1]+=int(row["success"])
        state_ids.add(case["observation"]["state_id"])
        camera_ids.add(case["observation"]["camera_id"])
    check(len(state_ids)==12 and counts[("sft","id")]==[12,7] and counts[("sft","ood")]==[12,1]
          and counts[("grpo","id")]==[12,10] and counts[("grpo","ood")]==[12,3],
          "R2-B independent control outcomes changed")
    r1_states={r["state_id"] for r in r1_dataset["observations"].values()}
    overlap=sorted(state_ids & r1_states)
    check(not overlap,"R2-B independent states unexpectedly overlap R1")
    result=dict(status="VERIFIED",independent_run=str(run),validation=str(validation),
                independent_episodes=len(rows),independent_states=len(state_ids),
                r1_state_overlap=overlap,controls={f"{m}_{v}":dict(episodes=counts[(m,v)][0],
                    successes=counts[(m,v)][1]) for m in MODELS for v in ("id","ood")},
                diagnostic_gate_c=dict(status="REPORTED_IN_R2_REPORT; local episode files unavailable",
                    report=str(report_path),r1_states=3,views_per_state=2,
                    sft_canonical="2/3",grpo_canonical="2/3",
                    sft_shifted="0/3",grpo_shifted="0/3"),
                interpretation="Gate C overlaps a 3-state/1-shift subset of R1; Gate D has different states and cameras. Neither provides success labels for all 27 R1 camera pairs.",
                source_hashes={str(p):digest(p) for p in [validation,report_path,*paths]})
    save(out/"existing_eval_outcomes.json",result)
    return result


def make_figures(out, outcomes, sources, interactions, state_rows, comp, slot_rows, feature_comp,
                 geometry_rows, pair_rows, r1, captures, dataset, support, norm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42})
    colors={"sft":"#336c9c","grpo":"#c66b47"}
    folder=out/"figures"; folder.mkdir()
    def export(fig,name):
        fig.tight_layout()
        for ext in ("pdf","png"): fig.savefig(folder/(name+"."+ext),dpi=180)
        plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(13,3.4))
    names=("both_success","gained","both_fail","lost")
    for i,t in enumerate((1.0,1.6)):
        rr=[next(r for r in outcomes if r["temperature"]==t and r["outcome"]==n) for n in names]
        ax[0].bar(np.arange(4)+i*.37,[r["delta_entropy"] for r in rr],width=.35,label=f"T={t}")
    ax[0].set_xticks(np.arange(4)+.18,["Both success\n63","Gained\n67","Both fail\n19","Lost\n1"])
    ax[0].set_title("Outcome: matched initial states"); ax[0].set_ylabel("GRPO − SFT entropy (nats)");ax[0].legend()
    for i,t in enumerate((1.0,1.6)):
        rr=[next(r for r in sources if r["temperature"]==t and r["origin"]==m) for m in MODELS]
        ax[1].bar(np.arange(2)+i*.37,[r["delta_entropy"] for r in rr],width=.35,label=f"T={t}")
    ax[1].set_xticks(np.arange(2)+.18,["SFT source","GRPO source"]);ax[1].set_title("Observation source")
    rr=[r for r in interactions if r["temperature"]==1.0]
    for i,m in enumerate(MODELS):
        ax[2].bar(np.arange(4)+i*.37,[next(r["delta_entropy"] for r in rr if r["outcome"]==n and r["origin"]==m) for n in names],width=.35,color=colors[m],label=m.upper())
    ax[2].set_xticks(np.arange(4)+.18,["Success","Gained","Fail","Lost"]);ax[2].set_title("Outcome × source, T=1");ax[2].legend()
    export(fig,"figure_01_stage1_consolidation")
    fig,ax=plt.subplots(1,5,figsize=(14,3.4))
    for axis,key,title in zip(ax,("js","centered_logit_l2","mu_normalized_abs","greedy_translation_l2","w1_normalized"),
                              ("JS (nats)","Centered logit L2","Expected action |Δ|\nnormalized bins","Greedy translation L2\ncommand units","W1 normalized bins")):
        for r in state_rows:
            if r["temperature"]==1.0:
                axis.scatter(0 if r["model"]=="sft" else 1,r[key],c=colors[r["model"]],s=18)
        for state in sorted({r["state_id"] for r in state_rows}):
            rr={r["model"]:r for r in state_rows if r["temperature"]==1.0 and r["state_id"]==state}
            axis.plot((0,1),(rr["sft"][key],rr["grpo"][key]),color="0.8",zorder=0)
        axis.set(xticks=(0,1),xticklabels=("SFT","GRPO"),title=title)
    fig.suptitle("Same-state camera sensitivity, 9 states / 27 pairs, T=1")
    export(fig,"figure_02_camera_sensitivity")
    fig,ax=plt.subplots(2,3,figsize=(11,6.5))
    for row_index,key in enumerate(("js","mu_normalized_abs")):
        mats=[]
        for m in MODELS:
            rr=[r for r in slot_rows if r["temperature"]==1.0 and r["model"]==m]
            mat=np.array([[mean([r for r in rr if r["chunk"]==c and r["dimension"]==DIMENSIONS[d]],key)
                           for d in range(7)] for c in range(8)])
            mats.append(mat)
        for col,mat in enumerate((mats[0],mats[1],mats[1]-mats[0])):
            axis=ax[row_index,col]
            limit=max(float(np.max(mats[0])),float(np.max(mats[1])))
            difference_limit=float(np.max(np.abs(mats[1]-mats[0])))
            im=axis.imshow(mat,aspect="auto",cmap="coolwarm" if col==2 else "viridis",
                           vmin=-difference_limit if col==2 else 0,
                           vmax=difference_limit if col==2 else limit)
            axis.set(title=("SFT","GRPO","GRPO − SFT")[col]+": "+key,
                     yticks=range(8),ylabel="Chunk",xticks=range(7),xticklabels=DIMENSIONS)
            fig.colorbar(im,ax=axis,shrink=.7)
    export(fig,"figure_03_action_slot_sensitivity")
    fig,grid=plt.subplots(2,2,figsize=(12,8))
    ax=grid.ravel()
    from matplotlib.lines import Line2D
    suite_colors={"libero_goal":"#2a708f","libero_object":"#8056a3","libero_spatial":"#bd7133"}
    suite_names={"libero_goal":"Goal","libero_object":"Object","libero_spatial":"Spatial"}
    def short_state(state):
        suite=next(s for s in suite_colors if state.startswith(s+"-"))
        return suite_names[suite][0]+str(int(state.rsplit("-s",1)[1]))
    feature_by_state={(r["state_id"],r["feature"]):r for r in feature_comp}
    for r in comp:
        if r["temperature"]!=1.0: continue
        state=r["state_id"]
        color=suite_colors[r["suite"]]
        points=(
            (feature_by_state[state,"vision"]["delta_relative_fro"],r["delta_centered_logit_l2"]),
            (r["delta_centered_logit_l2"],r["delta_js"]),
            (r["delta_js"],r["delta_mu_normalized_abs"]),
        )
        for axis,(x,y) in zip(ax[:3],points):
            axis.scatter(x,y,c=color,s=55,edgecolors="white",linewidths=.7,zorder=3)
            axis.annotate(short_state(state),(x,y),xytext=(5,4),textcoords="offset points",fontsize=8,color=color)
    labels=(
        ("A. Vision to logits","GRPO − SFT vision relative change","GRPO − SFT centered-logit L2"),
        ("B. Logits to distribution","GRPO − SFT centered-logit L2","GRPO − SFT camera JS (nats)"),
        ("C. Distribution to action","GRPO − SFT camera JS (nats)","GRPO − SFT expected |Δaction| (normalized)"),
    )
    for axis,(title,xlabel,ylabel) in zip(ax[:3],labels):
        axis.set(title=title,xlabel=xlabel,ylabel=ylabel)
        axis.axvline(0,color="0.7",linewidth=.8,zorder=0)
        axis.axhline(0,color="0.7",linewidth=.8,zorder=0)
        axis.grid(alpha=.15)
    ax[0].legend(handles=[Line2D([0],[0],marker="o",linestyle="",color=color,label=suite_names[suite])
                          for suite,color in suite_colors.items()],title="Original task",fontsize=8,loc="upper left")
    by_state=groupby([r for r in state_rows if r["temperature"]==1.0],("state_id",))
    for _,rr in sorted(by_state.items()):
        by={r["model"]:r for r in rr}
        ax[3].plot([by[m]["canonical_entropy"] for m in MODELS],
                   [by[m]["mu_normalized_abs"] for m in MODELS],color="0.82",linewidth=1,zorder=0)
        for model in MODELS:
            r=by[model]
            ax[3].scatter(r["canonical_entropy"],r["mu_normalized_abs"],
                          c=colors[model],marker="o" if model=="sft" else "s",
                          s=45,edgecolors="white",linewidths=.6,zorder=3)
    ax[3].set(title="D. Entropy versus action sensitivity",
              xlabel="Canonical action-token entropy (nats)",
              ylabel="Camera expected |Δaction| (normalized)")
    ax[3].legend(handles=[Line2D([0],[0],marker="o",linestyle="",color=colors["sft"],label="SFT"),
                          Line2D([0],[0],marker="s",linestyle="",color=colors["grpo"],label="GRPO")],
                 title="Policy; gray line = same state",fontsize=8)
    ax[3].grid(alpha=.15)
    fig.suptitle("Camera response across 9 physical states (3 camera shifts averaged per state), T=1",fontsize=14)
    export(fig,"figure_04_functional_mapping")
    fig,ax=plt.subplots(1,4,figsize=(13,3.3))
    for m in MODELS:
        xs=[]; series=[[],[],[],[]]
        for t in TEMPS:
            rr=[r for r in pair_rows if r["model"]==m and r["temperature"]==t]
            gg=[r for r in geometry_rows if r["model"]==m and r["temperature"]==t and r["view"]=="canonical"]
            xs.append(t)
            for s,val in zip(series,(mean(gg,"entropy"),mean(rr,"js"),mean(rr,"mu_normalized_abs"),mean(rr,"w1_normalized"))):s.append(val)
        for axis,ys in zip(ax,series):axis.plot(xs,ys,"o-",color=colors[m],label=m.upper())
    for axis,title in zip(ax,("Canonical entropy (nats)","Camera JS (nats)","Expected |Δa| (normalized)","Camera W1 (normalized)")):
        axis.set(xlabel="Temperature",title=title);axis.legend()
    export(fig,"figure_05_temperature_intervention")
    fig,ax=plt.subplots(1,3,figsize=(12,3.4))
    gg=[r for r in geometry_rows if r["temperature"]==1.0 and r["view"]=="canonical"]
    for m in MODELS:
        rr=[r for r in gg if r["model"]==m]
        ax[0].scatter([r["entropy"] for r in rr],[r["jacobian_spectral"] for r in rr],s=3,alpha=.15,c=colors[m],label=m.upper())
        ax[1].scatter([r["entropy"] for r in rr],[r["action_gradient_norm"] for r in rr],s=3,alpha=.15,c=colors[m])
    ll=csv_read(out/"metrics/local_action_prediction.csv")
    ll=[r for r in ll if float(r["temperature"])==1.0]
    ax[2].scatter([float(r["predicted_delta_mu"]) for r in ll],[float(r["actual_delta_mu"]) for r in ll],s=3,alpha=.12)
    ax[0].set(xlabel="Canonical entropy",ylabel="Softmax Jacobian spectral norm");ax[0].legend()
    ax[1].set(xlabel="Canonical entropy",ylabel="Expected-action gradient norm")
    ax[2].set(xlabel="Local predicted Δμ",ylabel="Actual finite Δμ")
    export(fig,"figure_06_softmax_action_geometry")
    # Deterministic representative selection at pair level. One action slot per case:
    # maximum canonical-vs-perturbed JS averaged across models at T=1.
    bypair=groupby([r for r in pair_rows if r["temperature"]==1.0],("pair_id",))
    ranked=sorted((next(r for r in rr if r["model"]=="grpo")["mu_normalized_abs"]-
                   next(r for r in rr if r["model"]=="sft")["mu_normalized_abs"],pid[0])
                  for pid,rr in bypair.items())
    pair_score=[]
    for key,rr in bypair.items():
        pair_score.append(dict(pid=key[0],js=mean(rr,"js"),action=mean(rr,"mu_normalized_abs"),
                               entropy=mean(rr,"abs_dh")))
    high_js_low_action=max(pair_score,key=lambda r:(r["js"]/(r["action"]+EPS),r["pid"]))["pid"]
    low_entropy_high_action=max(pair_score,key=lambda r:(r["action"]/(r["entropy"]+EPS),r["pid"]))["pid"]
    candidates=([x[1] for x in reversed(ranked)], [x[1] for x in ranked],
                [r["pid"] for r in sorted(pair_score,key=lambda r:(r["js"]/(r["action"]+EPS),r["pid"]),reverse=True)],
                [r["pid"] for r in sorted(pair_score,key=lambda r:(r["action"]/(r["entropy"]+EPS),r["pid"]),reverse=True)])
    selected=[]
    for choices in candidates:
        selected.append(next(pid for pid in choices if pid not in selected))
    fig,ax=plt.subplots(2,2,figsize=(14,8))
    case_rows=[]
    for axis,pid,rule in zip(ax.flat,selected,("largest GRPO increase","largest GRPO decrease",
                                                   "large JS / small action","small entropy / large action")):
        pair=next(p for p in dataset["pairs"] if p["pair_id"]==pid)
        slot_group=groupby([r for r in slot_rows if r["temperature"]==1.0 and r["pair_id"]==pid],
                           ("chunk","dimension"))
        def slot_score(rr):
            by={r["model"]:r for r in rr}
            if rule.startswith("largest"):
                value=by["grpo"]["mu_normalized_abs"]-by["sft"]["mu_normalized_abs"]
                return value if rule.endswith("increase") else -value
            if rule.startswith("large JS"):
                return mean(rr,"js")/(mean(rr,"mu_normalized_abs")+EPS)
            return mean(rr,"mu_normalized_abs")/(mean(rr,"abs_dh")+EPS)
        chunk,label=max(slot_group,key=lambda key:(slot_score(slot_group[key]),key))
        dim=DIMENSIONS.index(label)
        probabilities={}
        case_colors={
            ("sft","canonical"):"#2468a0",
            ("sft","perturbed"):"#16a6a4",
            ("grpo","canonical"):"#d45a32",
            ("grpo","perturbed"):"#8c56ad",
        }
        annotations=[]
        for m in MODELS:
            detail=[]
            for view,oid,ls in (("canonical",pair["id"],"-"),("perturbed",pair["ood"],"--")):
                record=captures["policies"][m][oid]["data"]
                with np.load(r1/record["file"],allow_pickle=False) as z: logits=z["action.logits"][chunk*7+dim]
                prob=softmax(logits[None,:],1.0)[0]
                probabilities[(m,view)]=prob
                order=np.argsort(norm,kind="stable")
                axis.plot(norm[order],prob[order],ls,color=case_colors[(m,view)],
                          linewidth=1.9,alpha=.9,label=m.upper()+" "+view)
                mu=float(np.sum(prob*norm)); greedy=float(norm[prob.argmax()])
                entropy=float(-np.sum(prob*np.log(prob)))
                detail.append((mu,greedy,entropy))
                case_rows.append(dict(rule=rule,pair_id=pid,model=m,view=view,chunk=chunk,dimension=label,
                                      expected_normalized=mu,greedy_normalized=greedy,entropy=entropy))
            w=float(wasserstein1(probabilities[(m,"canonical")][None,:],
                                 probabilities[(m,"perturbed")][None,:],norm[None,:])[0])
            annotations.append(f"{m.upper()}: μ {detail[0][0]:+.2f}→{detail[1][0]:+.2f}; "
                               f"greedy {detail[0][1]:+.2f}→{detail[1][1]:+.2f}; "
                               f"H {detail[0][2]:.2f}→{detail[1][2]:.2f}; W1 {w:.3f}")
        axis.set(title=rule+"\n"+pid+f"  |  chunk {chunk}, {label}",
                 xlabel="Ordered normalized action bin",ylabel="Probability")
        axis.text(.98,.96,"\n".join(annotations),
                  ha="right",va="top",transform=axis.transAxes,fontsize=7.2,
                  bbox=dict(facecolor="white",edgecolor="none",alpha=.8))
    ax.flat[0].legend(fontsize=7)
    csv_write(out/"metrics/representative_cases.csv",case_rows)
    export(fig,"figure_07_case_distributions")


def report(out, outcomes, sources, state_rows, comp, feature_comp, geometry_rows, matched, eval_evidence):
    at=[r for r in comp if r["temperature"]==1.0]
    keys=("js","abs_dh","centered_logit_l2","mu_normalized_abs","w1_normalized",
          "greedy_translation_l2","greedy_rotation_l2","greedy_gripper_abs")
    result={k:dict(mean=mean(at,"delta_"+k),median=float(np.median([r["delta_"+k] for r in at])),
                   positive_states=sum(r["delta_"+k]>0 for r in at),states=len(at)) for k in keys}
    feature_summary={name:dict(mean=mean([r for r in feature_comp if r["feature"]==name],"delta_relative_fro"),
                                positive_states=sum(r["delta_relative_fro"]>0 for r in feature_comp
                                                    if r["feature"]==name)) for name in FEATURES}
    residual=max(r["jacobian_residual"] for r in geometry_rows)
    save(out/"summary.json",dict(state_level_t1_delta=result,feature_state_t1_delta=feature_summary,
                                 entropy_matched=matched,existing_closed_loop=eval_evidence["controls"],
                                 softmax_power_residual_max=residual,
                                 outcome_t1={r["outcome"]:r["delta_entropy"] for r in outcomes if r["temperature"]==1.0},
                                 source_t1={r["origin"]:r["delta_entropy"] for r in sources if r["temperature"]==1.0}))
    text=["# RL-induced policy concentration and camera functional sensitivity","",
          "## 1. Executive summary","",
          "VERIFIED OBSERVATION: Stage 1 and R1 use distinct observation banks. Stage 1 has 150 matched initial states; R1 has 9 physical states, 27 camera pairs and 3 original tasks.",
          "EMPIRICAL ASSOCIATION: The following R1 values are GRPO minus SFT, after averaging 3 camera perturbations within each physical state. Positive values mean larger GRPO camera sensitivity.",
          "At T=1, GRPO has larger camera JS in 7/9 states, yet smaller normalized expected-action change and W1 in 9/9 states. This supports a probability-to-action dissociation in the sampled diagnostic cases; it does not establish harm or benefit.",""]
    text.extend(["| Metric, T=1 | State mean Δ | Positive states / 9 |","|---|---:|---:|"])
    for k,v in result.items(): text.append(f"| {k} | {v['mean']:.5g} | {v['positive_states']}/9 |")
    text.extend(["","## 2. Research question and hypotheses","",
       "H1/H2: concentration may help or harm; these offline comparisons cannot establish either. H3/H4: feature and downstream differences are observable, not causally localized. H5: token distribution and action changes can diverge.","",
       "## 3. Existing Stage 1 evidence","",
       "VERIFIED OBSERVATION: T=1 outcome-conditioned mean ΔH (GRPO − SFT, nats), using matched initial state as unit:",""])
    for r in outcomes:
        if r["temperature"]==1.0: text.append(f"- {r['outcome']}: {r['delta_entropy']:.5f}, n={r['initial_states']} states")
    text.extend(["",f"SFT-source ΔH={next(r['delta_entropy'] for r in sources if r['temperature']==1.0 and r['origin']=='sft'):.5f}; GRPO-source ΔH={next(r['delta_entropy'] for r in sources if r['temperature']==1.0 and r['origin']=='grpo'):.5f}. The lost group has n=1 and supports no inference.","",
       "## 4. R1 data integrity and experimental scope","",
       "VERIFIED OBSERVATION: See integrity_audit.json. Each pair retains state, proprioception, task, language and controller while RGB and camera metadata differ. Saved 56×256 logits reproduce greedy tokens and native decoded actions. The R1 capture itself stores no completed-task outcome, but R2-B later ran closed-loop evaluations on a subset of R1 states and on independent states.","",
       "## 5. Probability-space sensitivity","",
       "EMPIRICAL ASSOCIATION: See slot_metrics.csv and pair_metrics.csv for entropy, JS, top-1, margins, centered logits and temperature-dependent results. Natural-log JS is bounded by ln(2). The state mean GRPO−SFT camera JS is +0.02509 nats and centered-logit L2 is +46.88 at T=1. The JS sign is positive in 7/9 states and the logit L2 sign in 9/9; leave-one-task-out means remain positive (leave_one_out.csv).","",
       "## 6. Physical action-space sensitivity","",
       "VERIFIED OBSERVATION: Greedy differences use saved native decoded commands; expected-action and W1 use audited ordered bin support. Translation, rotation and gripper retain separate units. These are commands, not measured motion.",
       "EMPIRICAL ASSOCIATION: GRPO−SFT state mean normalized expected-action |Δ| is −0.03787 and normalized W1 is −0.04120, both negative in all 9 states. Greedy translation command L2 difference is −0.08564 on the state mean and positive in only 3/9 states. These negative action-space results run counter to a simple 'more JS implies more action change' interpretation.","",
       "## 7. Representation and functional mapping analysis","",
       "EMPIRICAL ASSOCIATION: Saved vision, projector and transformer tensors permit finite same-state camera differences. Token-index comparisons do not imply spatial correspondence. Feature-to-logit ratios are directional descriptive gains.",
       f"GRPO−SFT relative feature difference is {feature_summary['vision']['mean']:+.5f} at vision ({feature_summary['vision']['positive_states']}/9 positive states) and {feature_summary['transformer.31']['mean']:+.5f} at transformer.31 ({feature_summary['transformer.31']['positive_states']}/9 positive states). This is compatible with downstream amplification as a hypothesis, but cross-checkpoint representation coordinates and scaling prevent causal localization.","",
       "## 8. Softmax geometry","",
       f"MATHEMATICAL DERIVATION: J=(diag(p)−ppᵀ)/T. The symmetric matrix-free power iteration reports a maximum residual of {residual:.3g}; see softmax_geometry.csv. It describes the softmax stage only.","",
       "## 9. Temperature-controlled intervention","",
       "MATHEMATICAL DERIVATION: Temperatures 0.8, 1, 1.2, 1.6, 2 rescale stored logits. Positive temperature preserves greedy argmax. This is an offline probability intervention, not retraining or recovery evidence.","",
       f"EMPIRICAL ASSOCIATION: Canonical mean entropy was matched to {matched['target']:.4f} nats with one fixed temperature per model: SFT T={matched['fitted_temperature']['sft']:.4f}, GRPO T={matched['fitted_temperature']['grpo']:.4f}. Achieved values were {matched['achieved_entropy']['sft']:.4f} and {matched['achieved_entropy']['grpo']:.4f}. At this match, state mean GRPO−SFT camera JS={matched['state_level_delta']['js']['mean']:.5f} ({matched['state_level_delta']['js']['positive_states']}/9 positive states); normalized expected-action sensitivity={matched['state_level_delta']['mu_normalized_abs']['mean']:.5f} ({matched['state_level_delta']['mu_normalized_abs']['positive_states']}/9 positive); normalized W1={matched['state_level_delta']['w1_normalized']['mean']:.5f} ({matched['state_level_delta']['w1_normalized']['positive_states']}/9 positive). The model difference is therefore not explained by canonical mean entropy alone.","",
       "## 10. Representative cases","",
       "EMPIRICAL ASSOCIATION: Figure 7 uses deterministic pair-level rules for the largest positive/negative GRPO-minus-SFT expected-action sensitivity, large JS relative to action change, and large action relative to entropy change. Distinct cases are chosen; within each, the slot maximizing the rule is plotted. Cases are diagnostic.","",
       "## 11. Alternative explanations","",
       "Camera changes can alter visual features, downstream mapping, or both. Same-state pairing controls physical state but does not isolate a causal module. Scalar marginal statistics do not describe joint chunks.",
       "VERIFIED OBSERVATION: Existing R2-B Gate D independent closed-loop episode files record SFT 7/12 canonical and 1/12 shifted successes, and GRPO 10/12 canonical and 3/12 shifted successes. These 12 states and their camera views do not overlap the 9-state R1 capture, so they cannot be attached as per-pair success labels to Figures 2–7. The R2 report also records Gate C on three R1 trial-0 states: SFT and GRPO each 2/3 canonical, 0/3 shifted. Gate C's per-episode files are not present locally; see existing_eval_outcomes.json.","",
       "## 12. Limitations and unsupported claims","",
       "UNSUPPORTED CLAIM: population-level robustness, a success label for every R1 camera pair, harmful concentration, causal visual localization, exact network Jacobian spectra/Hessians/flatness. R1 has only 9 states and 3 tasks. R2-B closed-loop outcomes exist, but Gate C covers only a 3-state subset and Gate D uses independent states/cameras. The R1 task set includes Object rather than Stage 1 Long. The copied Stage 1 analysis lacks unrelated figure files; required numeric inputs are present.","",
       "## 13. Implications for FTM/FLA","",
       "HYPOTHESIS: Feature intervention is worth testing as a localization probe because vision and late-transformer changes differ, but the present action-space result does not show an overall GRPO camera-sensitivity penalty. The existing independent R2-B closed-loop controls favor GRPO over SFT on these small subsets; selected module rollbacks did not show aggregate independent shifted improvement. FTM/FLA improvement remains unestablished and M1 training evidence remains gated.","",
       "## 14. Implications for ERC and gradient geometry","",
       "UNSUPPORTED CLAIM: ERC would prevent any observed camera sensitivity. Checkpoint-only probability changes do not reveal training-time policy updates or causal gradient geometry. The observed JS/action dissociation does not supply evidence for functionally detrimental concentration, so ERC is not currently justified as the next intervention.","",
       "## 15. Recommended next experiment","",
       "The smallest immediate step is to recover the existing Gate C per-episode outcome files and join their three R1 states and one shifted camera per state to the saved R1 sensitivity metrics. That is a limited association, not a 27-pair success-conditioned analysis. Further FTM/FLA evaluation remains subject to the M1 data gate. No new experiment was run here.",""])
    (out/"REPORT.md").write_text("\n".join(text))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1",type=Path,default=ROOT/"outputs/analysis/distribution_generality/stage1-20261118T035126Z-2960548")
    parser.add_argument("--r1",type=Path,default=ROOT/"outputs/research/R1/r1-capture-20261127T063211Z-3098626")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve()
    check(not out.exists(),"Output already exists")
    analysis=args.stage1/"analysis"
    check(analysis.is_dir() and args.r1.is_dir(),"Missing source run")
    out.mkdir(parents=True)
    outcomes,sources,interactions=stage1(analysis,out)
    dataset,captures,manifest,support,norm,pair_views=audit(args.r1,args.stage1,out)
    global _STATS
    _STATS=manifest["action_norm_stats"]
    slot,pairs,features,geometry,local=analyze(args.r1,dataset,captures,support,norm,pair_views,out)
    states,comp,feature_comp=aggregate(pairs,features,slot,out)
    matched=entropy_matched(args.r1,dataset,captures,support,norm,out)
    eval_evidence=existing_closed_loop_evidence(dataset,out)
    make_figures(out,outcomes,sources,interactions,states,comp,slot,feature_comp,geometry,pairs,args.r1,captures,dataset,support,norm)
    result=report(out,outcomes,sources,states,comp,feature_comp,geometry,matched,eval_evidence)
    source_files=[analysis/n for n in ("episodes.csv","outcomes.csv","suites.csv","metrics.json")]
    source_files += [args.r1/n for n in ("status.json","dataset.json","captures.json","comparisons.json")]
    source_files += [args.stage1/"workers"/m/"manifest.json" for m in MODELS]
    source_files += [ROOT/"outputs/research/R2B/r2b-independent-summary-20261130/validation.json",
                     ROOT/"reports/research/R2/REPORT.md"]
    source_files += [Path(__file__)]
    commit=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,text=True,capture_output=True,check=True).stdout.strip()
    save(out/"manifest.json",dict(schema=1,command="python -B scripts/analysis/r1_functional_sensitivity.py --output "+str(out),
        stage1=str(args.stage1.resolve()),r1=str(args.r1.resolve()),sources={str(p.resolve()):digest(p) for p in source_files},
        git_commit=commit,temperatures=TEMPS,epsilon=EPS,aggregation="slots -> camera pair -> physical state -> task",
        numerical_contract="nats; native action-bin support; normalized W1/expected action and separate decoded command units",
        output_files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob("*")) if p.is_file()}))
    print(json.dumps(dict(status="PASS",output=str(out),states=9,pairs=27,slots=len(slot),summary=result),indent=2))


if __name__=="__main__":
    main()
