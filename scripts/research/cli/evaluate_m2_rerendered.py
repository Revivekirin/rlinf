"""Matched SFT/GRPO/GRPO+FTM rollouts on an exposed, freshly sealed R1 case."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
EXPOSED_MANIFEST = "configs/research/m2_dev_gateb_grpo_v1.json"
EXPOSED_SHA256 = "c50ea06a3afce34a4ac49dfcdc19901f0bebc3a104dd58088253cf969349e2ce"
R2_GATE_C_CONFIG = "configs/research/r2b_closed_loop.json"
R2_GATE_C_SHA256 = "820cb171bc9ba0e2e6c06040b7e6acc49a463a01d37f5d56f1ebcb671abdba83"
R2_GATE_D_RUN = "outputs/research/R2B/r2b-independent-20261130T055801Z-3655414"
R2_GATE_D_MANIFEST_SHA256 = "7f5f419375a50382afbe376ac32512f5a42983e708d3641996c3f101797cfc3c"
R2_GATE_D_INITIALIZATIONS_SHA256 = "407b5a59a824fffa82a627eef6e3e4c027322db430a93e01ce7d9dcb58a46530"


def exposed_cases(dataset, selected, all_exposed):
    """Freeze the complete exposed R1 set without duplicating nominal starts."""
    if not all_exposed:
        return selected
    if len(dataset.get("observations", {})) != 36 or len(dataset.get("pairs", [])) != 27:
        raise ValueError("Complete archived R1 exposure set is unavailable")
    reference = list(selected.values())
    if len({(case["seed"], case["horizon"]) for case in reference}) != 1:
        raise ValueError("Pilot seed and horizon differ across views")
    seed, horizon = reference[0]["seed"], reference[0]["horizon"]
    cases = {}
    for obs_id, observation in sorted(dataset["observations"].items()):
        view = "id" if observation["camera_id"] == "canonical" else "ood"
        case = {"pair_id": observation["state_id"] if view == "id" else obs_id,
                "view": view, "observation": observation, "seed": seed, "horizon": horizon}
        key = hashlib.sha256(json.dumps(case, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if key in cases:
            raise ValueError("Repeated R1 observation identity")
        cases[key] = case
    if {case["observation"]["observation_id"] for case in cases.values()} != set(dataset["observations"]):
        raise ValueError("Incomplete exposed R1 observation set")
    return cases


def r2_gate_c_cases(dataset, config):
    """Reuse R2 Gate C's exposed highest-severity trial-0 camera selection."""
    if (config.get("diagnostic_trial") != 0 or config.get("diagnostic_horizon") != 520
            or config.get("policy_seed") != 3101
            or config.get("camera_selection") != "highest sealed R1 severity per original task"):
        raise ValueError("R2 Gate C diagnostic selection changed")
    chosen = {}
    for pair in sorted(dataset["pairs"], key=lambda row: row["pair_id"]):
        shifted = dataset["observations"][pair["ood"]]
        if shifted["trial"] != config["diagnostic_trial"]:
            continue
        suite = shifted["task"]["suite"]
        if (suite not in chosen or shifted["variant"]["difficulty_level"] >
                dataset["observations"][chosen[suite]["ood"]]["variant"]["difficulty_level"]):
            chosen[suite] = pair
    if set(chosen) != {"libero_goal", "libero_object", "libero_spatial"}:
        raise ValueError("R2 Gate C's three exposed original tasks are unavailable")
    cases = {}
    for pair in chosen.values():
        for view in ("id", "ood"):
            observation = dataset["observations"][pair[view]]
            case = {"pair_id": pair["pair_id"], "view": view,
                    "observation": observation, "seed": config["policy_seed"],
                    "horizon": config["diagnostic_horizon"]}
            key = hashlib.sha256(json.dumps(case, sort_keys=True, allow_nan=False).encode()).hexdigest()
            if key in cases:
                raise ValueError("Repeated R2 Gate C case identity")
            cases[key] = case
    if len(cases) != 6:
        raise ValueError("R2 Gate C requires three complete nominal/Camera pairs")
    return cases


def r2_gate_d_cases(root, read_json, sha):
    """Bind every previously exposed Gate D start, without outcome selection."""
    run = root / R2_GATE_D_RUN
    manifest_path, starts_path = run / "manifest.json", run / "initializations.json"
    if (sha(manifest_path) != R2_GATE_D_MANIFEST_SHA256
            or sha(starts_path) != R2_GATE_D_INITIALIZATIONS_SHA256
            or read_json(run / "manifest-seal.json")["sha256"] != sha(manifest_path)
            or read_json(run / "initializations-seal.json")["sha256"] != sha(starts_path)):
        raise ValueError("Exposed R2 Gate D manifests or seals changed")
    manifest, starts = read_json(manifest_path), read_json(starts_path)
    plan = manifest["independent"]
    config = plan["config"]
    if (manifest.get("phase") != "independent" or len(plan["cases"]) != 12
            or len(starts) != 24 or config["trials"] != [3, 4]
            or config["horizon"] != 520 or config["policy_seed"] != 3101):
        raise ValueError("Exposed R2 Gate D case schedule changed")
    cases, seen = {}, set()
    for spec in plan["cases"]:
        pair_id = f"{spec['state_id']}-plus-{spec['variant']['id']}"
        for view, obs_id in (("id", f"{spec['state_id']}-canonical"), ("ood", pair_id)):
            entry = starts[obs_id]
            observation = entry["observation"]
            if (observation["state_id"] != spec["state_id"]
                    or observation["trial"] != spec["trial"]
                    or observation["task"] != spec["task"]
                    or observation["source"]["bddl_sha256"] != spec["source"]["bddl_sha256"]
                    or observation["source"]["init_sha256"] != spec["source"]["init_sha256"]
                    or observation["variant"] != (spec["variant"] if view == "ood" else None)
                    or observation["observation_id"] != obs_id):
                raise ValueError("Exposed R2 Gate D observation differs from its sealed plan")
            data = observation["data"]
            if sha(run / "initializations" / data["file"]) != data["sha256"]:
                raise ValueError("Exposed R2 Gate D initialization data changed")
            case = {"pair_id": pair_id, "view": view, "observation": observation,
                    "subset": spec["subset"], "seed": config["policy_seed"],
                    "horizon": config["horizon"]}
            key = hashlib.sha256(json.dumps(case, sort_keys=True, allow_nan=False).encode()).hexdigest()
            if key in cases or obs_id in seen:
                raise ValueError("Repeated R2 Gate D observation")
            cases[key] = case
            seen.add(obs_id)
    if len(cases) != 24 or set(starts) != seen:
        raise ValueError("Incomplete exposed R2 Gate D observation set")
    return cases, run / "initializations"


def evaluate(args, out):
    import numpy as np
    import torch

    from scripts.common.integrity import array_hash, sha
    from scripts.research.cli.ftm import source_policy
    from scripts.research.core.artifacts import write_json
    from scripts.research.data.camera_pairs import load_arrays, save_arrays
    from scripts.research.data.expert_rlds import verify_provisional_baseline_manifest
    from scripts.research.data.simulator_state import require_same_state
    from scripts.research.environments.libero import environment_factory
    from scripts.research.experiments.closed_loop import rollout_with_adapter
    from scripts.research.metrics.outcomes import paired_m2_arms
    from scripts.research.models.checkpoint import read_json
    from scripts.research.models.ftm_checkpoint import load_adapter
    from scripts.research.models.rlinf_oft import RLinfOFTAdapter

    root = args.root.resolve()
    source_path = root / EXPOSED_MANIFEST
    if sha(source_path) != EXPOSED_SHA256:
        raise ValueError("Exposed R1/R2 diagnostic selection changed")
    source = read_json(source_path)
    selected = source["cases"]
    if (source.get("protocol") != "development_diagnostic" or len(selected) != 2
            or {case["view"] for case in selected.values()} != {"id", "ood"}
            or len({case["pair_id"] for case in selected.values()}) != 1):
        raise ValueError("Expected one previously exposed canonical/Camera pair")
    case_source = root / source["case_source_manifest"]
    if sha(case_source) != source["case_source_manifest_sha256"]:
        raise ValueError("R2 source case manifest changed")
    r1 = root / "outputs/research/R1" / read_json(case_source)["r1"]
    if (sha(r1 / "dataset.json") != source["r1_dataset_sha256"]
            or sha(r1 / "status.json") != source["r1_status_sha256"]
            or read_json(r1 / "status.json")["status"] != "PASS"):
        raise ValueError("Exposed R1 source data changed")
    dataset = read_json(r1 / "dataset.json")
    replay = r1
    if args.r2_gate_d:
        cases, replay = r2_gate_d_cases(root, read_json, sha)
    elif args.r2_gate_c:
        gate_c_path = root / R2_GATE_C_CONFIG
        if sha(gate_c_path) != R2_GATE_C_SHA256:
            raise ValueError("R2 Gate C protocol file changed")
        cases = r2_gate_c_cases(dataset, read_json(gate_c_path))
    else:
        cases = exposed_cases(dataset, selected, args.all_exposed_r1)
    identities = {}
    config_by_role, checkpoint_by_role = {}, {}
    for role in ("grpo", "sft"):
        upstream, config, stats, checkpoint = source_policy(root, role, args.checkpoint_root)
        config_by_role[role], checkpoint_by_role[role] = config, checkpoint
        if role == "grpo":
            if any(source["checkpoint"].get(key) != checkpoint[key] for key in ("repo_id", "revision")):
                raise ValueError("GRPO checkpoint differs from exposed source cases")
            verified_source = verify_provisional_baseline_manifest(args.source_manifest, stats)
            _module, metadata = load_adapter(args.adapter_directory, expected_checkpoint=checkpoint)
            if (metadata.get("status") != "PROVISIONAL"
                    or metadata["dataset"].get("timing_status") != "INFERRED"
                    or metadata["dataset"].get("manifest_sha256") != sha(args.source_manifest)
                    or metadata["dataset"].get("sample_order_sha256") != verified_source["sample_order_sha256"]
                    or metadata["training"].get("updates") != 1000):
                raise ValueError("Expected trained provisional GRPO FTM adapter")
    with TemporaryDirectory(prefix="m2-rerendered-") as staging:
        open_case = environment_factory(root, args.assets, staging, r1, dataset)
        for key, case in sorted(cases.items()):
            archived = load_arrays(replay, case["observation"]["data"])
            with open_case(case, preparing=True) as (_env, alignment, measured, arrays):
                archived_state_match = all(np.array_equal(archived[name], arrays[name])
                                           for name in archived if name.startswith("state_"))
                if not args.r2_gate_d:
                    require_same_state({name: value for name, value in archived.items() if name.startswith("state_")},
                                       {name: value for name, value in arrays.items() if name.startswith("state_")},
                                       case["observation"]["state_id"], case["view"], "rerendered preflight")
                if (measured["controller"] != case["observation"]["controller"]
                        or measured["camera"] != case["observation"]["camera"]
                        or measured["language"] != case["observation"]["language"]
                        or measured["source"]["selected_init_sha256"] !=
                        case["observation"]["source"]["selected_init_sha256"]
                        or not args.r2_gate_d and not np.array_equal(
                            arrays["proprio_policy"], archived["proprio_policy"])):
                    raise ValueError("Rerendered case changes source, controller, camera, instruction or proprioception")
                identities[key] = {"model_sha256": measured["model_sha256"],
                                   "rgb_sha256": array_hash(arrays["main_image_policy"]),
                                   "proprio_sha256": array_hash(arrays["proprio_policy"]),
                                   "archived_model_sha256": case["observation"]["model_sha256"],
                                   "archived_rgb_sha256": array_hash(archived["main_image_policy"]),
                                   "archived_state_match": archived_state_match,
                                   "state_sha256": alignment["state_sha256"],
                                   "controller_sha256": alignment["controller_sha256"],
                                   "view": case["view"],
                                   "state_id": case["observation"]["state_id"]}
        by_state = {}
        for identity in identities.values():
            by_state.setdefault(identity["state_id"], []).append(identity)
        for group in by_state.values():
            nominal = [item for item in group if item["view"] == "id"]
            shifted = [item for item in group if item["view"] == "ood"]
            if (len(nominal) != 1 or len(shifted) != (3 if args.all_exposed_r1 else 1)
                    or any(item["model_sha256"] != nominal[0]["model_sha256"]
                           or item["state_sha256"] != nominal[0]["state_sha256"]
                           or item["controller_sha256"] != nominal[0]["controller_sha256"]
                           or item["proprio_sha256"] != nominal[0]["proprio_sha256"]
                           or item["rgb_sha256"] == nominal[0]["rgb_sha256"] for item in shifted)):
                raise ValueError("Rerendered pair lacks same state/model or distinct camera images")
        manifest = {"schema": 1, "status": "PROVISIONAL", "protocol": "rerendered_exposed_diagnostic",
                    "scope": ("R2 Gate D's 24 exposed observations; 520-step horizon; fresh sealed state/model/RGB; never final evaluation"
                              if args.r2_gate_d else
                              "R2 Gate C's six exposed trial-0 observations; 520-step horizon; fresh model/RGB; never final evaluation"
                              if args.r2_gate_c else
                              "all 36 exposed R1 observations; fresh model/RGB; never final evaluation"
                              if args.all_exposed_r1 else
                              "previously exposed R1/R2 case identities; fresh model/RGB; never final evaluation"),
                    "selection": ("R2_gate_D_all_exposed" if args.r2_gate_d else
                                  "R2_gate_C_trial_0" if args.r2_gate_c else
                                  "complete_exposed_R1" if args.all_exposed_r1 else "R1_R2_gate_B_pair"),
                    "selection_config_sha256": R2_GATE_C_SHA256 if args.r2_gate_c else None,
                    "r2_gate_d_manifest_sha256": R2_GATE_D_MANIFEST_SHA256 if args.r2_gate_d else None,
                    "r2_gate_d_initializations_sha256": R2_GATE_D_INITIALIZATIONS_SHA256 if args.r2_gate_d else None,
                    "exact_R1_replay": False, "exact_R2_replay": False,
                    "source_manifest_sha256": sha(source_path),
                    "r1_dataset_sha256": sha(r1 / "dataset.json"),
                    "training_manifest_sha256": sha(args.source_manifest),
                    "adapter_metadata_sha256": sha(args.adapter_directory / "metadata.json"),
                    "checkpoints": {role: {name: checkpoint[name] for name in
                                           ("repo_id", "revision", "config_sha256", "dataset_statistics_sha256")}
                                    for role, checkpoint in checkpoint_by_role.items()},
                    "cases": cases, "rerendered_identities": identities,
                    "inference": {"native_action_preparation": "openvla_oft", "do_sample": False}}
        write_json(out / "manifest.json", manifest)
        write_json(out / "manifest-seal.json", {"sha256": sha(out / "manifest.json")})
        if args.preflight_only:
            summary = {"status": "PROVISIONAL", "phase": "PREFLIGHT_PASS",
                       "scope": manifest["scope"], "cases": len(cases),
                       "archived_state_matches": sum(item["archived_state_match"]
                                                     for item in identities.values()),
                       "views": {view: sum(case["view"] == view for case in cases.values())
                                 for view in ("id", "ood")},
                       "exact_R1_replay": False, "exact_R2_replay": False,
                       "manifest_sha256": sha(out / "manifest.json")}
            write_json(out / "summary.json", summary)
            return summary
        results, compute = {}, {}
        for role in ("grpo", "sft"):
            policy = RLinfOFTAdapter.load(upstream, config_by_role[role])
            arms = ("grpo", "grpo_ftm") if role == "grpo" else ("sft",)
            for arm in arms:
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                started = time.monotonic()
                rows = []
                for key, case in sorted(cases.items()):
                    with open_case(case, preparing=True) as (env, alignment, measured, arrays):
                        expected = identities[key]
                        if (measured["model_sha256"] != expected["model_sha256"]
                                or array_hash(arrays["main_image_policy"]) != expected["rgb_sha256"]
                                or array_hash(arrays["proprio_policy"]) != expected["proprio_sha256"]
                                or alignment["state_sha256"] != expected["state_sha256"]):
                            raise ValueError("Current case differs from sealed rerendered identity")
                        torch.manual_seed(case["seed"])
                        torch.cuda.manual_seed_all(case["seed"])
                        trajectory, outcome = rollout_with_adapter(
                            env, policy, case["observation"]["language"], case["horizon"],
                            adapter_directory=args.adapter_directory if arm == "grpo_ftm" else None,
                            checkpoint=checkpoint_by_role["grpo"] if arm == "grpo_ftm" else None)
                    episode = out / "episodes" / arm / key
                    episode.mkdir(parents=True, exist_ok=False)
                    data = save_arrays(episode / "trajectory.npz", trajectory)
                    row = {**outcome, "status": "PASS", "case": case, "arm": arm,
                           "checkpoint": manifest["checkpoints"][role], "data": data,
                           "rerendered_identity": expected}
                    write_json(episode / "status.json", row)
                    rows.append(row)
                    print(json.dumps({"phase": "EPISODE", "arm": arm, "completed": len(rows),
                                      "total": len(cases), "success": row["success"]}), flush=True)
                results[arm] = rows
                compute[arm] = {"runtime_seconds": time.monotonic() - started,
                                "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
                                "policy_queries": sum(len(row["query_inputs"]) for row in rows),
                                "executed_steps": sum(row["steps"] for row in rows)}
            del policy
            gc.collect()
            torch.cuda.empty_cache()
        paired_ftm = paired_m2_arms(results["grpo"], results["grpo_ftm"])
        paired_sft = paired_m2_arms(results["grpo"], results["sft"])
        subsets = {}
        if args.r2_gate_d:
            for subset in ("new_states", "new_tasks"):
                subsets[subset] = {
                    "paired_grpo_vs_ftm": paired_m2_arms(
                        [row for row in results["grpo"] if row["case"]["subset"] == subset],
                        [row for row in results["grpo_ftm"] if row["case"]["subset"] == subset]),
                    "paired_grpo_vs_sft": paired_m2_arms(
                        [row for row in results["grpo"] if row["case"]["subset"] == subset],
                        [row for row in results["sft"] if row["case"]["subset"] == subset]),
                }
        rates = {}
        for arm, rows in results.items():
            rates[arm] = {}
            for view in ("id", "ood"):
                subset = [row for row in rows if row["case"]["view"] == view]
                successes = sum(bool(row["success"]) for row in subset)
                rates[arm][view] = {"n": len(subset), "successes": successes,
                                    "success_rate": successes / len(subset)}
        summary = {"status": "PROVISIONAL", "phase": "EVALUATED",
                   "scope": manifest["scope"], "exact_R1_replay": False,
                   "exact_R2_replay": False,
                   "success_rates": rates,
                   "paired_grpo_vs_ftm": paired_ftm, "paired_grpo_vs_sft": paired_sft,
                   "subsets": subsets,
                   "archived_state_matches": sum(item["archived_state_match"]
                                                 for item in identities.values()),
                   "compute": compute, "manifest_sha256": sha(out / "manifest.json")}
        write_json(out / "summary.json", summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--adapter-directory", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true",
                        help="Verify all selected case and source identities without loading a policy")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all-exposed-r1", action="store_true",
                           help="Use all 9 nominal and 27 Camera observations previously exposed in R1")
    selection.add_argument("--r2-gate-c", action="store_true",
                           help="Use R2 Gate C's three exposed trial-0 pairs and 520-step horizon")
    selection.add_argument("--r2-gate-d", action="store_true",
                           help="Use all twelve previously exposed R2 Gate D pairs and 520-step horizon")
    args = parser.parse_args()
    from scripts.research.core.artifacts import create_run, write_json
    from scripts.common.integrity import sha

    out = create_run(args.root, args.run_id, stage="M2")
    status = {"status": "FAIL", "protocol": "rerendered_exposed_diagnostic", "scope": "PROVISIONAL"}
    try:
        summary = evaluate(args, out)
        status.update(status="PROVISIONAL", phase=summary["phase"], summary_sha256=sha(out / "summary.json"))
        print(json.dumps(summary, indent=2))
    except BaseException as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        (out / "error.log").write_text(traceback.format_exc())
        print(json.dumps({"run": str(out), "status": "FAIL", "error": status["error"]}))
        raise
    finally:
        write_json(out / "status.json", status)


if __name__ == "__main__":
    main()
