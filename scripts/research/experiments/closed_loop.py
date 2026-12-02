"""Bounded, immutable R2-B closed-loop episodes on R1 diagnostic cases."""

from contextlib import nullcontext
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np

from scripts.common.integrity import array_hash, sha
from scripts.research.core.artifacts import write_json
from scripts.research.core.r1 import prior_evidence, sealed_files, validate_run
from scripts.research.data.camera_pairs import load_arrays, save_arrays
from scripts.research.experiments.module_rollback import hash_object
from scripts.research.experiments.outcome_selection import cases, evidence
from scripts.research.metrics.outcomes import outcomes
from scripts.research.models.checkpoint import AuditBlocked, inspect_checkpoint, read_json


def rollout(env, predict, prepare, horizon):
    """Step fresh observations until the explicit task predicate or horizon."""
    if horizon <= 0 or env.success():
        raise ValueError("Invalid horizon or initially successful task")
    trajectories, chunks, tokens, inputs, executed, predicates = [env.state()], [], [], [], [], []
    success = False
    while len(executed) < horizon and not success:
        rgb, proprio = env.observation()
        chunk, token_ids = predict(rgb, proprio)
        if (chunk.shape != (8, 7) or token_ids.shape != (8, 7) or token_ids.dtype.kind not in "iu"
                or not np.isfinite(chunk).all() or np.any((token_ids < 31744) | (token_ids >= 32000))):
            raise ValueError("Invalid native RLinf action chunk")
        inputs.append([array_hash(rgb), array_hash(proprio)])
        chunks.append(chunk.copy())
        tokens.append(token_ids.copy())
        prepared = prepare(chunk.copy())
        if prepared.shape != (8, 7) or not np.isfinite(prepared).all():
            raise ValueError("Invalid executable action chunk")
        for command in prepared[:horizon - len(executed)]:
            env.advance(command.copy())
            executed.append(command.copy())
            trajectories.append(env.state())
            success = env.success()
            predicates.append(success)
            if success:
                break
    return {
        "states": np.stack(trajectories), "decoded": np.stack(chunks),
        "tokens": np.stack(tokens), "executed": np.stack(executed),
        "success_checks": np.asarray(predicates, dtype=bool),
    }, {"steps": len(executed), "success": success, "reason": "success" if success else "horizon",
        "query_inputs": inputs}


def rollout_with_adapter(env, policy, language, horizon, *, adapter_directory=None, checkpoint=None):
    """Run native decoding and action preparation with a scoped M2 adapter."""
    import torch
    from rlinf.envs.action_utils import prepare_actions_for_libero
    from scripts.research.capture.equivalence import to_array

    if adapter_directory is not None and checkpoint is None:
        raise ValueError("Adapter evaluation requires source checkpoint provenance")
    context = (policy.attach_adapter(adapter_directory, expected_checkpoint=checkpoint)
               if adapter_directory is not None else nullcontext())

    def predict(rgb, proprio):
        actions, result = policy.predict({
            "main_images": torch.from_numpy(rgb.copy()).unsqueeze(0),
            "states": torch.from_numpy(proprio.copy()).unsqueeze(0),
            "task_descriptions": [language],
        })
        return to_array(actions)[0], to_array(result["forward_inputs"]["action_tokens"])[0]

    with context:
        return rollout(env, predict,
                       lambda action: prepare_actions_for_libero(action[None], "openvla_oft")[0],
                       horizon)


def run_m2_adapter_episodes(out, manifest, open_case, policy, *, max_units):
    """Resume an immutable M2 batch using the existing R2 simulator and rollout path."""
    import torch
    from scripts.research.capture.equivalence import to_array

    out = Path(out)
    if out.parent.name != "M2" or max_units <= 0:
        raise ValueError("M2 results require outputs/research/M2/<run_id> and a positive batch")
    cases = manifest.get("cases")
    if (manifest.get("schema") != 1 or not isinstance(cases, dict) or not cases
            or any(hash_object(case) != key for key, case in cases.items())
            or manifest.get("role") not in {"sft", "grpo"}
            or not isinstance(manifest.get("checkpoint"), dict)):
        raise ValueError("M2 cases or checkpoint identity are not sealed")
    if manifest.get("protocol") == "development_diagnostic":
        root = out.parents[3]
        source_path = root / manifest["case_source_manifest"]
        source = read_json(source_path)
        r1 = root / "outputs/research/R1" / source["r1"]
        source_cases = list(source["cases"].values())
        if (sha(source_path) != manifest.get("case_source_manifest_sha256")
                or sha(r1 / "dataset.json") != manifest.get("r1_dataset_sha256")
                or sha(r1 / "status.json") != manifest.get("r1_status_sha256")
                or any(case not in source_cases for case in cases.values())
                or manifest["checkpoint"] != source["selection"]["checkpoints"][manifest["role"]]
                or manifest.get("exposure") != "R1/R2B Gate B cases; prior outcomes exposed; never final evaluation"):
            raise ValueError("M2 development cases differ from their sealed R1/R2B source")
    elif manifest.get("protocol") == "sealed_camera_panel":
        root = out.parents[3]
        expected = bind_m2_camera_panel(root, root / "outputs/research/M2" / manifest["geometry_run"],
                                        manifest["checkpoint"], manifest["role"],
                                        adapter_directory=manifest.get("adapter_directory"))
        if expected != manifest:
            raise ValueError("M2 Camera panel differs from its measured, checkpoint-bound source")
    elif manifest.get("protocol") is not None:
        raise ValueError("Unknown M2 evaluation protocol")
    adapter_directory = manifest.get("adapter_directory")
    if adapter_directory is not None:
        metadata_path = Path(adapter_directory) / "metadata.json"
        if not metadata_path.is_file() or sha(metadata_path) != manifest.get("adapter_metadata_sha256"):
            raise ValueError("M2 adapter metadata differs from the frozen plan")
    if out.exists():
        if read_json(out / "manifest.json") != manifest:
            raise ValueError("M2 resume changes the frozen manifest")
        if read_json(out / "manifest-seal.json")["sha256"] != sha(out / "manifest.json"):
            raise ValueError("M2 manifest seal changed")
        (out / "episodes").mkdir(exist_ok=True)
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "manifest.json", manifest)
        write_json(out / "manifest-seal.json", {"sha256": sha(out / "manifest.json")})
        (out / "episodes").mkdir()
    completed = {}
    for directory in sorted((out / "episodes").iterdir()):
        if not directory.is_dir() or directory.is_symlink() or directory.name not in cases:
            raise ValueError("Unexpected M2 episode artifact")
        row = read_json(directory / "status.json")
        sealed_files(directory, row)
        if (row.get("status") != "PASS" or row.get("case") != cases[directory.name]
                or row.get("checkpoint") != manifest["checkpoint"]
                or row.get("adapter_metadata_sha256") != manifest.get("adapter_metadata_sha256")
                or row.get("model_clean") is not True):
            raise ValueError("M2 episode does not match the frozen plan")
        completed[directory.name] = row
    pending = [(key, case) for key, case in sorted(cases.items()) if key not in completed][:max_units]
    for key, case in pending:
        before_buffers = {name: array_hash(to_array(value)) for name, value in policy.model.named_buffers()}
        before_hooks = {name: (tuple(module._forward_hooks), tuple(module._forward_pre_hooks))
                        for name, module in policy.model.named_modules()}
        before_flags = {name: parameter.requires_grad for name, parameter in policy.model.named_parameters()}
        before_modes = {name: module.training for name, module in policy.model.named_modules()}
        with open_case(case) as (env, alignment):
            torch.manual_seed(case["seed"])
            torch.cuda.manual_seed_all(case["seed"])
            random.seed(case["seed"])
            np.random.seed(case["seed"])
            trajectory, result = rollout_with_adapter(
                env, policy, case["observation"]["language"], case["horizon"],
                adapter_directory=adapter_directory, checkpoint=manifest["checkpoint"],
            )
        if (before_buffers != {name: array_hash(to_array(value)) for name, value in policy.model.named_buffers()}
                or before_hooks != {name: (tuple(module._forward_hooks), tuple(module._forward_pre_hooks))
                                    for name, module in policy.model.named_modules()}
                or before_flags != {name: parameter.requires_grad for name, parameter in policy.model.named_parameters()}
                or before_modes != {name: module.training for name, module in policy.model.named_modules()}):
            raise ValueError("M2 adapter rollout left model buffers, hooks or flags changed")
        with TemporaryDirectory(prefix="m2-episode-", dir=out) as tmp:
            directory = Path(tmp) / key
            directory.mkdir()
            data = save_arrays(directory / "trajectory.npz", trajectory)
            row = {**result, "schema": 1, "status": "PASS", "case": case,
                   "checkpoint": manifest["checkpoint"],
                   "adapter_metadata_sha256": manifest.get("adapter_metadata_sha256"),
                   "alignment": alignment, "data": data, "model_clean": True,
                   "evidence_sha256": {data["file"]: data["sha256"]}}
            write_json(directory / "status.json", row)
            directory.rename(out / "episodes" / key)
            completed[key] = row
    return {"status": "COMPLETE" if len(completed) == len(cases) else "PARTIAL",
            "episodes": len(completed), "expected": len(cases),
            "outcomes": outcomes(completed.values()) if len(completed) == len(cases) else None}


def bind_m2_camera_panel(root, geometry_run, checkpoint, role, *, adapter_directory=None):
    """Bind an outcome-free measured M2 panel to one frozen policy identity."""
    from scripts.research.experiments.independent import verify_initializations

    root, geometry_run = Path(root).resolve(), Path(geometry_run).resolve()
    if geometry_run.parent != root / "outputs/research/M2" or role not in {"sft", "grpo"}:
        raise ValueError("Expected one sealed M2 geometry run and policy role")
    plan_path = geometry_run / "render-plan.json"
    plan = read_json(plan_path)
    if len(plan.get("cases", ())) != 24:
        raise ValueError("M2 panel requires 24 physical states")
    plus = root / "upstream/LIBERO-plus/libero/libero"
    catalog = read_json(plus / "benchmark/task_classification.json")
    for spec in plan["cases"]:
        task, source, variant = spec["task"], spec["source"], spec["variant"]
        if (not isinstance(task.get("suite"), str) or not isinstance(task.get("name"), str)
                or (task.get("original_id") is not None and
                    (not isinstance(task["original_id"], int) or task["original_id"] < 0))
                or source.get("bddl") != f"bddl_files/{task['suite']}/{task['name']}.bddl"
                or source.get("init") != f"init_files/{task['suite']}/{task['name']}.pruned_init"
                or any(sha(plus / source[key]) != source.get(key + "_sha256") for key in ("bddl", "init"))
                or not any(row["id"] == variant["id"] and row["name"] == variant["name"]
                           for row in catalog[task["suite"]])):
            raise ValueError("M2 original task or Camera identity lacks pinned source binding")
    all_cases = verify_initializations(geometry_run, plan)
    cases = {key: case for key, case in all_cases.items()
             if case["condition"]["policy"] == role and case["condition"]["group"] is None}
    if len(all_cases) != 96 or len(cases) != 48 or len({case["pair_id"] for case in cases.values()}) != 24:
        raise ValueError("Measured M2 panel does not have matched policy, state and view cases")
    if not all(checkpoint.get(key) for key in ("repo_id", "revision", "config_sha256", "dataset_statistics_sha256")):
        raise ValueError("Incomplete frozen checkpoint identity")
    manifest = {"schema": 1, "protocol": "sealed_camera_panel", "role": role,
                "checkpoint": checkpoint, "cases": cases,
                "geometry_run": geometry_run.name, "render_plan_sha256": sha(plan_path),
                "initializations_sha256": sha(geometry_run / "initializations.json"),
                "task_catalog_sha256": sha(plus / "benchmark/task_classification.json"),
                "exposure": "New Camera/state identities in inventoried records; external exposure unresolved"}
    if adapter_directory is not None:
        manifest["adapter_directory"] = str(Path(adapter_directory).resolve())
        manifest["adapter_metadata_sha256"] = sha(Path(adapter_directory) / "metadata.json")
    return manifest


def freeze(root, out, replay, r2a, summary, phase, args=None):
    validate_run(root, replay)
    r0_run = root / "outputs/research/R0" / read_json(replay / "provenance.json")["r0_3"]
    prior = prior_evidence(root, r0_run)
    experiment, candidates, source = evidence(r2a, summary)
    if (experiment["r1_status_sha256"] != sha(replay / "status.json")
            or experiment["dataset_sha256"] != sha(replay / "dataset.json")
            or experiment["r0_3_status_sha256"] != sha(r0_run / "status.json")
            or experiment["r0_2_comparison_sha256"] != prior[3]["r0_2_gate"]["files"]["comparison.json"]):
        raise ValueError("R2-A and R1/R0 provenance differs")
    for role, identity in experiment["checkpoints"].items():
        if any(identity[k] != prior[1][role][k] for k in ("repo_id", "revision")):
            raise ValueError("R2-A checkpoint identities differ from R0")
    config_path = root / "configs/research/r2b_closed_loop.json"
    config = read_json(config_path)
    if (config["schema"], config["alpha"], config["diagnostic_trial"]) != (1, 0.0, 0):
        raise ValueError("Unsupported closed-loop protocol")
    dataset = read_json(replay / "dataset.json")
    selection = {"candidates": candidates, "source": source, "checkpoints": experiment["checkpoints"]}
    manifest = {
        "schema": 1, "phase": phase, "design": "R1-aligned diagnostic closed-loop evaluation",
        "selection": selection, "config": config, "config_sha256": sha(config_path),
        "r1": replay.name, "r1_status_sha256": sha(replay / "status.json"),
        "cases": cases(dataset, candidates, phase, config) if phase != "independent" else {},
    }
    if phase == "independent":
        from scripts.research.experiments.independent import protocol

        config_path = args.config or (root / "configs/research/r2b_independent.json")
        runtime = args.gate_c_wall_seconds
        if runtime is None and (out / "manifest.json").exists():
            runtime = read_json(out / "manifest.json")["independent"]["budget"]["gate_c_wall_seconds"]
        plan = protocol(root, replay, args.diagnostic_run.resolve(), selection, read_json(config_path), runtime)
        manifest.update(independent=plan, design="R1-aligned independent closed-loop evaluation",
                        config_sha256=sha(config_path))
        manifest["selection"] = dict(selection, candidates=plan["candidates"])
    if (out / "manifest.json").exists():
        if read_json(out / "manifest.json") != manifest:
            raise ValueError("Resume changes the frozen closed-loop plan")
    else:
        write_json(out / "manifest.json", manifest)
        write_json(out / "manifest-seal.json", {"sha256": sha(out / "manifest.json")})
    if read_json(out / "manifest-seal.json")["sha256"] != sha(out / "manifest.json"):
        raise ValueError("Closed-loop manifest seal mismatch")
    (out / "episodes").mkdir(exist_ok=True)
    return manifest, dataset, prior, experiment["inventory"]["leaves"], r0_run


def episode_results(path, replay, manifest):
    records, controller_by_state = {}, {}
    captures = read_json(replay / "captures.json")["policies"]
    independent = manifest["phase"] == "independent"
    if independent:
        starts = read_json(path / "initializations.json")
    for directory in sorted((path / "episodes").iterdir()):
        key = directory.name
        case = manifest["cases"].get(key)
        if not case or not directory.is_dir() or directory.is_symlink():
            raise ValueError("Unexpected episode")
        row = read_json(directory / "status.json")
        sealed_files(directory, row)
        if (row["schema"] != 1 or row["case"] != case or hash_object(case) != key or row["status"] != "PASS"
                or type(row["success"]) is not bool or row["reason"] != ("success" if row["success"] else "horizon")
                or not 0 < row["steps"] <= case["horizon"]
                or (not row["success"] and row["steps"] != case["horizon"])):
            raise ValueError("Invalid episode identity or disposition")
        obs = case["observation"]
        policy = case["condition"]["policy"]
        if row["checkpoint"] != manifest["selection"]["checkpoints"][policy]:
            raise ValueError("Episode checkpoint differs from frozen plan")
        aligned = row["alignment"]
        hashes = obs["data"]["arrays"]
        if (aligned["state_sha256"] != {k: v["sha256"] for k, v in hashes.items() if k.startswith("state_")}
                or aligned["rgb_sha256"] != hashes["main_image_policy"]["sha256"]
                or aligned["model_sha256"] != obs["model_sha256"]
                or aligned["predicate"] != "ControlEnv.check_success"):
            raise ValueError("Episode initial state differs from R1")
        if independent and aligned != starts[obs["observation_id"]]["alignment"]:
            raise ValueError("Independent episode did not regenerate the sealed start")
        signature = aligned["controller_sha256"]
        if controller_by_state.setdefault(obs["state_id"], signature) != signature:
            raise ValueError("Controller initialization differs across a paired state")
        arrays = load_arrays(directory, row["data"])
        n = row["steps"]
        q = (n + 7) // 8
        if (set(arrays) != {"states", "decoded", "tokens", "executed", "success_checks"}
                or arrays["states"].ndim != 2 or arrays["states"].shape[0] != n + 1
                or not np.all(np.diff(arrays["states"][:, 0]) > 0)
                or arrays["executed"].shape != (n, 7)
                or arrays["decoded"].shape != (q, 8, 7) or arrays["tokens"].shape != (q, 8, 7)
                or array_hash(arrays["states"][0]) != hashes["state_flat"]["sha256"]
                or arrays["success_checks"].shape != (n,) or arrays["success_checks"].dtype != bool
                or bool(arrays["success_checks"][-1]) != row["success"] or arrays["success_checks"][:-1].any()
                or arrays["tokens"].dtype.kind not in "iu" or np.any((arrays["tokens"] < 31744) | (arrays["tokens"] >= 32000))
                or len(row["query_inputs"]) != q or row["model_clean"] is not True):
            raise ValueError("Closed-loop trajectory or cleanup evidence is invalid")
        first = row["query_inputs"][0]
        if first != [hashes[k]["sha256"] for k in ("main_image_policy", "proprio_policy")]:
            raise ValueError("First policy query does not use the verified observation")
        condition = case["condition"]
        if not independent and (condition["group"] is None or condition["alpha"] == 1):
            reference = captures[policy][obs["observation_id"]]["unhooked_hashes"]
            if any(array_hash(arrays[key][0]) != reference[r] for key, r in (
                ("decoded", "actions"), ("tokens", "action_tokens"),
            )):
                raise ValueError("Unmodified first query differs from sealed R1")
        weights = row["weights"]
        if condition["group"] is None:
            if weights is not None:
                raise ValueError("Unmodified policy has intervention evidence")
        elif (not weights["restored"] or not weights["non_selected_unchanged"]
              or weights["effective_changed"] <= 0 and condition["alpha"] == 0
              or weights["effective_changed"] != 0 and condition["alpha"] == 1):
            raise ValueError("Rollback failed its effective edit or cleanup check")
        elif condition["alpha"] == 0:
            selected = next(c for c in manifest["selection"]["candidates"] if c["group"] == condition["group"])
            if (weights["effective_changed"] != selected["effective_changed"]
                    or not np.isclose(weights["effective_l2"], selected["effective_l2"], rtol=1e-12, atol=0)):
                raise ValueError("Effective edit differs from the sealed R2-A candidate")
        records[key] = row
    complete = records.keys() == manifest["cases"].keys()
    if complete and manifest["phase"] == "smoke":
        references = {(r["case"]["view"], r["case"]["condition"]["label"]): r for r in records.values()}
        for view in ("id", "ood"):
            grpo = references[view, "grpo"]
            for label in ("alpha1", "grpo_repeat"):
                check = references[view, label]
                if any(grpo[key] != check[key] for key in ("success", "steps", "reason", "query_inputs")) or (
                    grpo["data"]["arrays"] != check["data"]["arrays"]
                ):
                    raise ValueError(f"Repeated GRPO or alpha=1 diverged: {view}/{label}")
    status = {"smoke": "SMOKE_PASS", "diagnostic": "DIAGNOSTIC_PASS", "independent": "HELDOUT_PASS"}[
        manifest["phase"]] if complete else "PARTIAL"
    if independent:
        from scripts.research.experiments.independent import engineering_ids

        return {"status": status, "episodes": len(records), "expected": len(manifest["cases"]),
                "engineering": "PASS" if engineering_ids(manifest["cases"]) <= records.keys() else "PARTIAL",
                "uncertainty": "Descriptive task-cluster bootstrap; states and both views stay together",
                "outcomes": outcomes(records.values())}
    return {"status": status, "episodes": len(records), "expected": len(manifest["cases"]),
            "uncertainty": "descriptive only; cameras paired within states; one state per original task",
            "outcomes": outcomes(records.values())}


def validate_closed_loop(path, replay):
    manifest = read_json(path / "manifest.json")
    if (manifest["schema"] != 1 or manifest["phase"] not in {"smoke", "diagnostic", "independent"}
            or read_json(path / "manifest-seal.json")["sha256"] != sha(path / "manifest.json")
            or manifest["r1_status_sha256"] != sha(replay / "status.json")):
        raise ValueError("Closed-loop manifest does not match R1")
    if manifest["phase"] == "independent":
        from scripts.research.experiments.independent import verify_initializations

        plan = manifest["independent"]
        if (plan["r1_dataset_sha256"] != sha(replay / "dataset.json")
                or plan["r1_sha256"] != manifest["r1_status_sha256"]
                or plan["candidates"] != manifest["selection"]["candidates"]
                or plan["checkpoints"] != manifest["selection"]["checkpoints"]):
            raise ValueError("Independent protocol provenance mismatch")
        if not (path / "initializations-seal.json").is_file() and not any((path / "episodes").iterdir()):
            return {"status": "PARTIAL", "episodes": 0, "expected": plan["budget"]["episodes"],
                    "engineering": "NOT_STARTED", "outcomes": {}}
        manifest["cases"] = verify_initializations(path, plan)
        return episode_results(path, replay, manifest)
    if cases(read_json(replay / "dataset.json"), manifest["selection"]["candidates"],
             manifest["phase"], manifest["config"]) != manifest["cases"]:
        raise ValueError("Case inventory differs from the frozen protocol")
    return episode_results(path, replay, manifest)


def execute(root, out, args):
    replay = args.r1.resolve()
    manifest, dataset, prior, groups, _ = freeze(root, out, replay, args.r2a.resolve(),
                                                args.r2a_summary.resolve(), args.rollout_phase, args)
    if args.preflight:
        return {"status": "PARTIAL", "gate": "D0" if args.rollout_phase == "independent" else "A",
                "candidate_count": len(manifest["selection"]["candidates"]),
                "expected_episodes": manifest.get("independent", {}).get("budget", {}).get("episodes", len(manifest["cases"])), "episodes": 0}
    if args.rollout_phase == "diagnostic":
        if not args.smoke_run:
            raise AuditBlocked("A passing Gate B run is required before diagnostic episodes")
        smoke = args.smoke_run.resolve()
        gate_manifest = read_json(smoke / "manifest.json")
        if (validate_closed_loop(smoke, replay)["status"] != "SMOKE_PASS"
                or any(gate_manifest[key] != manifest[key] for key in ("selection", "config_sha256"))):
            raise AuditBlocked("Gate B does not match this diagnostic candidate selection")
    try:
        import torch
    except ImportError as error:
        raise AuditBlocked("PyTorch unavailable") from error
    from scripts.research.cli.audit import UPSTREAM_PIN
    from scripts.research.data.simulator_state import PLUS_COMMIT, revision
    from scripts.research.environments.libero import environment_factory

    revision(root / "upstream/RLinf", UPSTREAM_PIN)
    revision(root / "upstream/LIBERO-plus", PLUS_COMMIT)
    if args.rollout_phase == "independent":
        from scripts.research.experiments.independent import engineering_ids, prepare

        plan = manifest["independent"]
        if not args.engineering and plan["budget"]["projected_wall_seconds"] is None:
            raise AuditBlocked("Freeze the measured Gate C wall time before the engineering run")
        if not args.engineering and (args.max_units is None or args.max_units > plan["config"]["max_batch_episodes"]):
            raise AuditBlocked("Independent batches require --max-units within the frozen budget")
        if args.engineering and args.max_units is not None and args.max_units < 12:
            raise ValueError("The engineering check requires all twelve paired conditions")
        with TemporaryDirectory(prefix="rlinf-r2b-independent-") as staging:
            stage = Path(staging)
            opening = environment_factory(root, args.assets, stage, out / "initializations", dataset)
            try:
                manifest["cases"] = prepare(out, plan, opening, replay, dataset)
            except (ValueError, OSError) as error:
                raise AuditBlocked(f"Independent simulator starts could not be sealed: {error}") from error
            current = episode_results(out, replay, manifest)
            engineer = engineering_ids(manifest["cases"])
            if not args.engineering and current["engineering"] != "PASS":
                raise AuditBlocked("Run the sealed engineering check before independent batches")
            pending = [(key, case) for key, case in manifest["cases"].items()
                       if (not args.engineering or key in engineer) and not (out / "episodes" / key).exists()]
            if not pending:
                return current
            if not torch.cuda.is_available():
                raise AuditBlocked("CUDA unavailable for independent closed-loop inference")
            return run_episodes(root, out, args, replay, manifest, prior, groups, pending, opening, torch)

    pending = [(key, case) for key, case in manifest["cases"].items() if not (out / "episodes" / key).exists()]
    episode_results(out, replay, manifest)
    if not pending:
        return validate_closed_loop(out, replay)

    with TemporaryDirectory(prefix="rlinf-r2b-plus-") as staging:
        open_case = environment_factory(root, args.assets, staging, replay, dataset)
        # Audit the real simulator and controller alignment before loading a policy.
        controllers = {}
        for case in {case["observation"]["observation_id"]: case for _, case in pending}.values():
            try:
                with open_case(case) as (_, alignment):
                    signature = alignment["controller_sha256"]
                    if controllers.setdefault(case["observation"]["state_id"], signature) != signature:
                        raise ValueError("Canonical and shifted controller state differs")
            except ValueError as error:
                raise AuditBlocked(f"R1 simulator replay could not be validated: {error}") from error
        if not torch.cuda.is_available():
            raise AuditBlocked("CUDA unavailable for native closed-loop inference")
        return run_episodes(root, out, args, replay, manifest, prior, groups, pending, open_case, torch)


def run_episodes(root, out, args, replay, manifest, prior, groups, pending, open_case, torch):
    import gc

    from rlinf.envs.action_utils import prepare_actions_for_libero
    from scripts.research.capture.equivalence import to_array
    from scripts.research.interventions.parameter import edited, live_parameters
    from scripts.research.models.rlinf_oft import RLinfOFTAdapter, baseline_config
    from scripts.research.models.runtime_evidence import load_r0_1
    from scripts.research.models.tensor_shards import indexed_tensors

    inventory, checkpoints, _, provenance, _ = prior
    cfg = read_json(root / "configs/research/checkpoint_audit.json")
    protocols = read_json(root / cfg["phase3a_manifest"])["protocols"]
    _, _, runtime, _ = load_r0_1(root, root / "outputs/research/R0" / Path(provenance["r0_1"]).name)
    indices, paths = {}, {}
    for role, reference in checkpoints.items():
        path = args.checkpoint_root.resolve() / reference["repo_id"].rsplit("/", 1)[-1]
        if inspect_checkpoint(path, cfg[role], inventory) != dict(reference, path=str(path)):
            raise ValueError(f"Authenticated checkpoint differs from R0: {role}")
        paths[role] = path
        indices[role] = indexed_tensors(path, reference["shards"])
    baselines = read_json(replay / "captures.json")["policies"]
    independent = manifest["phase"] == "independent"
    pending = sorted(pending, key=lambda entry: entry[1]["condition"]["policy"] != "sft")
    for role in ("sft", "grpo"):
        queued = [item for item in pending[:args.max_units] if item[1]["condition"]["policy"] == role]
        if not queued:
            continue
        adapter = RLinfOFTAdapter.load(root / "upstream/RLinf",
                                      baseline_config(protocols[role], cfg[role], paths[role]))
        parameters = live_parameters(adapter.model, runtime[role])
        if independent:
            from scripts.research.capture.activations import collect_observation

            obs_id = sorted(baselines[role])[0]
            record = read_json(replay / "dataset.json")["observations"][obs_id]
            sample = load_arrays(replay, record["data"])
            arrays, checked = collect_observation(adapter, sample["main_image_policy"], sample["proprio_policy"],
                                                 record["language"], obs_id, prior[4][role])
            baseline = baselines[role][obs_id]
            if (checked["unhooked_hashes"] != baseline["unhooked_hashes"]
                    or any(array_hash(value) != baseline["data"]["arrays"][key]["sha256"]
                           for key, value in arrays.items())):
                raise ValueError(f"{role} failed sealed R1 inference regression")
        try:
            for key, case in queued:
                condition = case["condition"]
                obs = case["observation"]
                group, alpha = condition["group"], condition["alpha"]
                edit = edited(parameters, groups[group]["parameters"], indices["sft"], indices["grpo"], alpha) if group else nullcontext()
                before = {name: array_hash(to_array(buf)) for name, buf in adapter.model.named_buffers()}
                hooks = {name: (tuple(module._forward_hooks), tuple(module._forward_pre_hooks))
                         for name, module in adapter.model.named_modules()}

                def predict(rgb, proprio):
                    action, data = adapter.predict({
                        "main_images": torch.from_numpy(rgb.copy()).unsqueeze(0),
                        "states": torch.from_numpy(proprio.copy()).unsqueeze(0),
                        "task_descriptions": [obs["language"]],
                    })
                    return to_array(action)[0], to_array(data["forward_inputs"]["action_tokens"])[0]

                print(f"Running {condition['label']} {case['view']} {obs['state_id']}", flush=True)
                with edit as weights, open_case(case) as (env, alignment):
                    torch.manual_seed(case["seed"])
                    torch.cuda.manual_seed_all(case["seed"])
                    random.seed(case["seed"])
                    np.random.seed(case["seed"])
                    trajectory, result = rollout(
                        env, predict, lambda action: prepare_actions_for_libero(action[None], "openvla_oft")[0],
                        case["horizon"],
                    )
                if (before != {name: array_hash(to_array(buf)) for name, buf in adapter.model.named_buffers()}
                        or hooks != {name: (tuple(module._forward_hooks), tuple(module._forward_pre_hooks))
                                     for name, module in adapter.model.named_modules()}):
                    raise ValueError("Unexpected model buffer or hook mutation")
                if not independent and (group is None or alpha == 1):
                    reference = baselines[role][obs["observation_id"]]["unhooked_hashes"]
                    if (array_hash(trajectory["decoded"][0]) != reference["actions"]
                            or array_hash(trajectory["tokens"][0]) != reference["action_tokens"]):
                        raise ValueError("Initial native inference differs from R1")
                if independent:
                    reference = read_json(out / "initializations.json")[obs["observation_id"]]["alignment"]
                    if alignment != reference:
                        raise ValueError("Independent episode start differs from the sealed initialization")
                with TemporaryDirectory(prefix="episode-", dir=out) as tmp:
                    directory = Path(tmp) / key
                    directory.mkdir()
                    data = save_arrays(directory / "trajectory.npz", trajectory)
                    write_json(directory / "status.json", {
                        **result, "schema": 1, "status": "PASS", "case": case, "run_id": out.name,
                        "data": data, "weights": weights, "model_clean": True, "alignment": alignment,
                        "checkpoint": manifest["selection"]["checkpoints"][role],
                        "evidence_sha256": {data["file"]: data["sha256"]},
                    })
                    directory.rename(out / "episodes" / key)
        finally:
            del parameters, adapter
            gc.collect()
            torch.cuda.empty_cache()
    return validate_closed_loop(out, replay)
