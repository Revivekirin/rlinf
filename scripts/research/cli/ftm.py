"""Gated nominal FTM training and existing R1-pair inference checks."""

import argparse
import json
from pathlib import Path
import subprocess

from scripts.common.integrity import array_hash, sha
from scripts.research.data.expert_rlds import SOURCE_REVISION, SUITES, audit_and_split, verify_source_inventory
from scripts.research.models.checkpoint import inspect_checkpoint, read_json
from scripts.research.models.rlinf_oft import MODEL_SHA, MODEL_SOURCE, RLinfOFTAdapter, baseline_config


ROOT = Path(__file__).resolve().parents[3]


def source_policy(root, role, checkpoint_root):
    config = read_json(root / "configs/research/checkpoint_audit.json")
    pin = config[role]
    protocol = read_json(root / config["phase3a_manifest"])["protocols"][role]
    checkpoint_path = checkpoint_root / pin["repo_id"].rsplit("/", 1)[-1]
    inventory = read_json(root / "manifests/models_130.json")
    inspected = inspect_checkpoint(checkpoint_path, pin, inventory)
    upstream = root / "upstream/RLinf"
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != "e05f71e80d14ab4b55e5027ee739cfbcc6b12b9d" or sha(upstream / MODEL_SOURCE) != MODEL_SHA:
        raise ValueError("Pinned upstream model source changed")
    loaded = baseline_config(protocol, pin, checkpoint_path)
    stats_file = checkpoint_path / "dataset_statistics.json"
    stats = read_json(stats_file)["libero_130_no_noops_trajall"]["action"]
    if (loaded["unnorm_key"] != "libero_130_no_noops_trajall"
            or stats["mask"] != [True] * 6 + [False]):
        raise ValueError("Unexpected checkpoint action normalization contract")
    provenance = {"repo_id": pin["repo_id"], "revision": pin["revision"],
                  "path": str(checkpoint_path), "verified_files": inspected["verified_files"],
                  "config_sha256": sha(checkpoint_path / "config.json"),
                  "dataset_statistics_sha256": sha(stats_file), "upstream_commit": revision,
                  "model_source_sha256": MODEL_SHA}
    return upstream, loaded, stats, provenance


def nominal_preflight(args):
    audit, rows, selected = audit_and_split(args.expert_root, args.suite, args.timing_evidence, args.split)
    verify_source_inventory(args.expert_root, args.suite, audit)
    upstream, config, stats, checkpoint = source_policy(args.root, args.role, args.checkpoint_root)
    dataset = {
        "protocol": "source_only", "manifest_sha256": sha(args.split),
        "dataset_name": SUITES[args.suite], "source_revision": SOURCE_REVISION,
        "source_files_sha256": audit["source"]["source_files_sha256"],
        "audit_sha256": sha(args.expert_root / "outputs/dataset_analysis/trajectory_data" / f"{args.suite}.json"),
        "timing_sha256": sha(args.timing_evidence), "split_sha256": sha(args.split),
        "camera": "nominal", "train_episodes": len(selected),
        "train_tasks": sorted({rows[episode_id]["task"] for episode_id in selected}),
    }
    return upstream, config, stats, checkpoint, dataset


def one_shot_preflight(args):
    from scripts.research.data.expert_rlds import audit_one_shot_manifest, sha_stats

    upstream, config, stats, checkpoint = source_policy(args.root, args.role, args.checkpoint_root)
    manifest = audit_one_shot_manifest(args.dataset_manifest, stats_sha256=sha_stats(stats))
    if manifest["source_checkpoint"] != {key: checkpoint[key] for key in ("repo_id", "revision")}:
        raise ValueError("One-shot manifest names a different source checkpoint")
    train = [row for row in manifest["episodes"] if row["partition"] == "train"]
    dataset = {"protocol": "one_shot_camera", "manifest_sha256": sha(args.dataset_manifest),
               "action_stats_sha256": sha_stats(stats),
               "train_episodes": len(train), "train_demonstrations": len({row["demo_id"] for row in train}),
               "train_timesteps": sum(row["length"] for row in train),
               "train_tasks": sorted({row["original_task"] for row in train}),
               "train_cameras": sorted({row["camera_id"] for row in train})}
    return upstream, config, stats, checkpoint, dataset


def train(args):
    import torch

    from scripts.research.data.expert_rlds import iter_nominal_samples
    from scripts.research.models.ftm import AttachedFTM, trainable_parameters
    from scripts.research.models.ftm_checkpoint import save_adapter
    from scripts.research.models.supervised_oft import native_inputs, supervised_forward

    upstream, config, stats, checkpoint, dataset = nominal_preflight(args)
    torch.manual_seed(args.seed)
    adapter = RLinfOFTAdapter.load(upstream, config)
    samples = iter_nominal_samples(args.expert_root, args.suite, stats, args.timing_evidence, args.split)
    with AttachedFTM(adapter.model) as attached:
        optimizer = torch.optim.AdamW(trainable_parameters(adapter.model), lr=args.lr, weight_decay=0)
        updates = 0
        for sample in samples:
            rgb = torch.from_numpy(sample["rgb"]).unsqueeze(0)
            state = torch.from_numpy(sample["state"]).unsqueeze(0)
            inputs = native_inputs(adapter.model, rgb, state, [sample["language"]])
            tokens = torch.tensor([sample["token_ids"]], dtype=torch.long, device=inputs["input_ids"].device)
            valid = torch.tensor([sample["valid_positions"]], dtype=torch.bool, device=tokens.device)
            optimizer.zero_grad(set_to_none=True)
            loss = supervised_forward(adapter.model, inputs, tokens, valid)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite supervised FTM loss")
            loss.backward()
            optimizer.step()
            updates += 1
            if updates >= args.max_updates:
                break
        if updates != args.max_updates:
            raise ValueError(f"Only {updates} supervised updates were available")
        metadata = save_adapter(args.output, attached.module, checkpoint=checkpoint, dataset=dataset,
                                stats=stats, training={"updates": updates, "lr": args.lr,
                                                       "seed": args.seed, "batch_size": 1,
                                                       "loss": "masked_native_action_ce"})
    print(json.dumps({"adapter": str(args.output), "updates": updates,
                      "checkpoint": metadata["checkpoint"]["repo_id"]}, indent=2))


def train_adapter(args):
    """One gated runner for FTM/FLA and source/one-shot supervision."""
    import time
    import torch

    from scripts.research.data.expert_rlds import (iter_balanced_nominal_samples,
                                                    iter_provisional_baseline_samples,
                                                    iter_one_shot_samples, verify_source_training_manifest,
                                                    verify_provisional_baseline_manifest)
    from scripts.research.models.ftm import AttachedFTM, trainable_parameters as ftm_parameters
    from scripts.research.models.fla import AttachedFLA, frozen_target_names, trainable_parameters as fla_parameters
    from scripts.research.models.ftm_checkpoint import save_adapter, save_fla_adapter
    from scripts.research.models.supervised_oft import native_inputs, supervised_forward

    if args.output.exists():
        raise FileExistsError(args.output)
    if args.bounded_test and args.protocol != "provisional_baseline":
        raise ValueError("Bounded optimizer tests require the provisional protocol")
    if args.protocol == "provisional_baseline" and not args.output.resolve().is_relative_to(
            (args.root / "outputs/research/M2").resolve()):
        raise ValueError("Provisional adapter output must be under outputs/research/M2")
    plan = read_json(args.plan)
    arm = plan["arms"].get(args.arm)
    if (plan.get("schema") != 1 or plan.get("status") != "PREREGISTERED_NOT_RUN"
            or arm != {"role": args.role, "adapter": args.adapter,
                       "protocol": "source_only" if args.protocol == "provisional_baseline" else args.protocol}):
        raise ValueError("Requested role, adapter or protocol differs from the frozen M2 arm")
    if args.protocol == "provisional_baseline" and (args.role != "grpo" or args.arm not in {"B3", "B7"}):
        raise ValueError("First provisional baseline is frozen to GRPO FTM/FLA")
    schedule = plan["schedule"]
    if (schedule["optimizer"] != "AdamW" or schedule["weight_decay"] != 0
            or args.lr != schedule["learning_rate"]
            or args.max_updates != (1 if args.bounded_test else schedule["max_updates"])
            or args.grad_accum != schedule["gradient_accumulation"] or args.seed != schedule["seed"]
            or args.rank != schedule["fla_rank"] or schedule["batch_size"] != 1
            or args.clip_grad_norm != schedule["clip_grad_norm_l2"]
            or schedule["checkpoint_selection"] != "final_update_only"):
        raise ValueError("Training settings differ from the frozen M2 baseline schedule")
    target_spec_path = args.root / schedule["fla_target_manifest"]
    target_names = (frozen_target_names(args.root, target_spec_path, rank=args.rank)
                    if args.adapter == "fla" else None)

    if args.protocol == "provisional_baseline":
        upstream, config, stats, checkpoint = source_policy(args.root, args.role, args.checkpoint_root)
        source_manifest = verify_provisional_baseline_manifest(args.source_manifest, stats)
        if len(source_manifest["sample_order"]) != schedule["max_updates"] * args.grad_accum:
            raise ValueError("Frozen provisional source sample count differs from schedule")
        if not args.bounded_test:
            if not args.bounded_evidence or not args.bounded_evidence.is_file():
                raise ValueError("Passing bounded real-data optimizer evidence is required")
            bounded = read_json(args.bounded_evidence)
            if (bounded.get("adapter") != "ftm" or bounded.get("dataset", {}).get("status") != "PROVISIONAL"
                    or bounded.get("training", {}).get("updates") != 1
                    or bounded.get("dataset", {}).get("manifest_sha256") != sha(args.source_manifest)
                    or bounded.get("checkpoint", {}).get("config_sha256") != checkpoint["config_sha256"]
                    or sha(args.bounded_evidence.parent / "adapter.pt") != bounded.get("adapter_sha256")
                    or set(bounded.get("training", {}).get("parameter_change_l2", {})) != {"gamma", "beta"}
                    or not all(value > 0 for value in bounded["training"]["parameter_change_l2"].values())
                    or not bounded["training"].get("parameter_gradient_norms")):
                raise ValueError("Bounded optimizer evidence differs from frozen provisional source")
        dataset = {"status": "PROVISIONAL", "protocol": "provisional_baseline",
                   "timing_status": "INFERRED", "promotion": "forbidden_without_new_evidence",
                   "manifest_sha256": sha(args.source_manifest), "action_stats_sha256": source_manifest["action_stats_sha256"],
                   "dataset_name": "Goal+Spatial+LIBERO-10", "source_revision": SOURCE_REVISION,
                   "sources": source_manifest["sources"], "evidence": source_manifest["evidence"],
                   "sample_order_sha256": source_manifest["sample_order_sha256"],
                   "camera": "nominal", "train_episodes": len(source_manifest["episodes"]),
                   "train_tasks": sorted({f"{row['suite']}/{row['task']}" for row in source_manifest["episodes"]})}
        samples = iter_provisional_baseline_samples(args.source_manifest, stats,
                                                    limit=1 if args.bounded_test else None)
    elif args.protocol == "source_only":
        source_manifest = verify_source_training_manifest(args.source_manifest)
        if len(source_manifest["sample_order"]) != args.max_updates * args.grad_accum:
            raise ValueError("Frozen source sample count differs from training schedule")
        upstream, config, stats, checkpoint = source_policy(args.root, args.role, args.checkpoint_root)
        dataset = {"protocol": "source_only", "manifest_sha256": sha(args.source_manifest),
                   "dataset_name": "Goal+Spatial+LIBERO-10", "source_revision": SOURCE_REVISION,
                   "sources": source_manifest["sources"], "sample_order_sha256": source_manifest["sample_order_sha256"],
                   "camera": "nominal", "train_episodes": len(source_manifest["episodes"]),
                   "train_tasks": sorted({f"{row['suite']}/{row['task']}" for row in source_manifest["episodes"]})}
        samples = iter_balanced_nominal_samples(args.source_manifest, stats)
    else:
        upstream, config, stats, checkpoint, dataset = one_shot_preflight(args)
        samples = iter_one_shot_samples(args.dataset_manifest, stats)
    if not args.integration_evidence or not args.integration_evidence.is_file():
        raise ValueError("A passing, checkpoint-bound real-model integration gate is required")
    integration = read_json(args.integration_evidence)
    required_checks = ("zero_identity", "attachment_cleanup", "base_unchanged", "adapter_gradients",
                       "action_logits", "native_decoding", "checkpoint_round_trip", "reload_equality",
                       "buffers_and_modes", "memory_recorded")
    evidence = integration.get("evidence")
    if (integration.get("schema") != 1 or not isinstance(evidence, dict)
            or set(evidence) != set(required_checks)
            or any(not isinstance(item, dict) or not item.get("path") or not item.get("explanation")
                   or not Path(item["path"]).is_file() or sha(Path(item["path"])) != item.get("sha256")
                   for item in evidence.values())
            or integration.get("status") != "VERIFIED" or integration.get("repo_id") != checkpoint["repo_id"]
            or integration.get("revision") != checkpoint["revision"]
            or integration.get("adapter") != args.adapter
            or integration.get("config_sha256") != checkpoint["config_sha256"]
            or integration.get("dataset_statistics_sha256") != checkpoint["dataset_statistics_sha256"]
            or not all(integration.get("checks", {}).get(key) is True for key in required_checks)):
        raise ValueError("Real-model integration evidence does not cover all required checks")
    torch.manual_seed(args.seed)
    policy = RLinfOFTAdapter.load(upstream, config)
    torch.cuda.reset_peak_memory_stats()
    attached_type, parameter_fn, save_fn = (
        (AttachedFTM, ftm_parameters, save_adapter) if args.adapter == "ftm"
        else (AttachedFLA, fla_parameters, save_fla_adapter)
    )
    started = time.monotonic()
    with attached_type(policy.model, **({} if args.adapter == "ftm" else {
            "rank": args.rank, "targets": target_names})) as attached:
        parameters = parameter_fn(policy.model)
        base_versions = {name: value._version for name, value in policy.model.named_parameters()
                         if not value.requires_grad}
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0)
        optimizer.zero_grad(set_to_none=True)
        updates = gradient_steps = valid_tokens = samples_seen = 0
        unique_steps, unique_demos = set(), set()
        losses, gradient_norms, parameter_gradient_norms = [], [], []
        initial_adapter = {name: value.detach().cpu().clone() for name, value in attached.module.named_parameters()}
        for sample in samples:
            rgb = torch.from_numpy(sample["rgb"]).unsqueeze(0)
            state = torch.from_numpy(sample["state"]).unsqueeze(0)
            inputs = native_inputs(policy.model, rgb, state, [sample["language"]])
            tokens = torch.tensor([sample["token_ids"]], dtype=torch.long, device=inputs["input_ids"].device)
            valid = torch.tensor([sample["valid_positions"]], dtype=torch.bool, device=tokens.device)
            loss = supervised_forward(policy.model, inputs, tokens, valid)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite masked action loss")
            (loss / args.grad_accum).backward()
            gradient_steps += 1
            samples_seen += 1
            valid_tokens += int(valid.sum())
            unique_steps.add((sample.get("suite", sample.get("original_task")), sample["episode_id"], sample["timestep"]))
            if sample.get("demo_id"):
                unique_demos.add(sample["demo_id"])
            losses.append(float(loss.detach().cpu()))
            if gradient_steps % args.grad_accum:
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, args.clip_grad_norm,
                                                        error_if_nonfinite=True)
            if not torch.isfinite(grad_norm):
                raise ValueError("Nonfinite adapter gradient norm")
            if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in parameters):
                raise ValueError("Missing or nonfinite adapter gradients")
            gradients = {name: float(torch.linalg.vector_norm(value.grad.detach()).cpu())
                         for name, value in attached.module.named_parameters()}
            if args.protocol == "provisional_baseline" and args.adapter == "ftm" and (
                    set(gradients) != {"gamma", "beta"} or any(value <= 0 for value in gradients.values())):
                raise ValueError("Missing or zero FTM gamma/beta gradients")
            parameter_gradient_norms.append(gradients)
            gradient_norms.append(float(grad_norm.detach().cpu()))
            optimizer.step()
            if any(not torch.isfinite(parameter).all() for parameter in parameters):
                raise ValueError("Nonfinite adapter parameter after optimization")
            if any(value._version != base_versions[name] for name, value in policy.model.named_parameters()
                   if name in base_versions):
                raise ValueError("Frozen base parameter changed during optimization")
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            if updates >= args.max_updates:
                break
        if updates != args.max_updates:
            raise ValueError(f"Only {updates} of {args.max_updates} requested updates available")
        parameter_changes = {name: float(torch.linalg.vector_norm(value.detach().cpu() - initial_adapter[name]))
                             for name, value in attached.module.named_parameters()}
        if args.protocol == "provisional_baseline" and (
                (args.adapter == "ftm" and any(change <= 0 for change in parameter_changes.values()))
                or (args.adapter == "fla" and not any(change > 0 for change in parameter_changes.values()))):
            raise ValueError("Provisional adapter parameters did not update")
        training = {"updates": updates, "gradient_steps": gradient_steps, "samples": samples_seen,
                    "unique_timesteps": len(unique_steps), "unique_demonstrations": len(unique_demos),
                    "valid_action_tokens": valid_tokens, "losses": losses,
                    "gradient_norms": gradient_norms, "parameter_change_l2": parameter_changes,
                    "parameter_gradient_norms": parameter_gradient_norms,
                    "frozen_base_version_integrity": True,
                    "optimizer": "AdamW", "lr": args.lr, "batch_size": 1,
                    "grad_accum": args.grad_accum, "seed": args.seed,
                    "clip_grad_norm": args.clip_grad_norm, "precision": str(next(policy.model.parameters()).dtype),
                    "runtime_seconds": time.monotonic() - started,
                    "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
                    "cuda_device": torch.cuda.get_device_name(),
                    "trainable_parameters": sum(p.numel() for p in parameters),
                    "integration_evidence_sha256": sha(args.integration_evidence),
                    "baseline_arm": args.arm, "plan_sha256": sha(args.plan),
                    "selection": "last_update", "bounded_test": args.bounded_test,
                    "fla_target_manifest_sha256": sha(target_spec_path) if target_names else None}
        metadata = save_fn(args.output, attached.module, checkpoint=checkpoint, dataset=dataset,
                           stats=stats, training=training)
        if args.adapter == "ftm":
            from scripts.research.models.ftm_checkpoint import load_adapter
            restored, restored_metadata = load_adapter(args.output, expected_checkpoint=checkpoint)
            if (restored_metadata != metadata or any(not torch.equal(value.detach().cpu(), restored.state_dict()[name])
                 for name, value in attached.module.state_dict().items())):
                raise ValueError("Trained adapter reload differs from saved state")
        else:
            from scripts.research.models.ftm_checkpoint import load_fla_adapter
            restored, restored_metadata = load_fla_adapter(args.output, policy.model, expected_checkpoint=checkpoint)
            if (restored_metadata != metadata or any(not torch.equal(value.detach().cpu(), restored.state_dict()[name])
                 for name, value in attached.module.state_dict().items())):
                raise ValueError("Trained adapter reload differs from saved state")
    print(json.dumps({"adapter": str(args.output), "updates": updates,
                      "parameters": training["trainable_parameters"],
                      "checkpoint": metadata["checkpoint"]["repo_id"]}, indent=2))


def train_b5_exploratory(args):
    """Three-update, separate PROVISIONAL_B5 probe; strict one-shot gate is untouched."""
    import io
    import time
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image
    import torch

    from scripts.research.cli.m2_b5_dataset import digest, paths, selected
    from scripts.research.data.action_labels import chunk_labels, encode_action
    from scripts.research.data.expert_rlds import sha_stats
    from scripts.research.models.ftm import AttachedFTM, trainable_parameters
    from scripts.research.models.ftm_checkpoint import load_adapter, save_adapter
    from scripts.research.models.supervised_oft import native_inputs, supervised_forward

    root = args.root.resolve()
    if (args.output.exists() or not args.output.resolve().is_relative_to(
            (root / "outputs/research/M2").resolve())):
        raise ValueError("New exploratory adapter directory must be inside M2 outputs")
    plan = read_json(args.plan)
    schedule = plan.get("bounded_schedule_if_conditions_pass", {})
    order = schedule.get("sample_order")
    threshold = plan.get("evidence_threshold", {})
    if (plan.get("schema") != 1 or plan.get("protocol") != "exploratory_one_shot_camera"
            or plan.get("status") != "PROVISIONAL_PREREGISTERED"
            or plan.get("promotable_to_verified") is not False
            or plan.get("episode_indices") != [450, 900, 1575]
            or not plan.get("no_strict_gate_bypass")
            or threshold.get("required_exact_stride1_matches") != [450, 1575]
            or threshold.get("unmatched_episode") != 900
            or plan.get("full_run_schedule") != "UNFROZEN"
            or (schedule.get("optimizer"), schedule.get("learning_rate"),
                schedule.get("weight_decay"), schedule.get("batch_size"),
                schedule.get("gradient_accumulation"), schedule.get("gradient_l2_clip"),
                schedule.get("seed"), schedule.get("updates"), schedule.get("sample_reuse"),
                schedule.get("checkpoint_selection")) !=
                ("AdamW", 1e-4, 0, 1, 1, 1.0, 3101, 3, "none", "last_update")
            or order != [{"episode_index": 450, "timestep": 69},
                         {"episode_index": 900, "timestep": 74},
                         {"episode_index": 1575, "timestep": 76}]):
        raise ValueError("Exploratory B5 plan differs from frozen three-update schedule")
    base, staging, selected_dir, manifests = paths(root)
    selection = selected(root)
    audit_path = args.audit.resolve()
    if not audit_path.is_relative_to((root / "outputs/research/M2").resolve()):
        raise ValueError("B5 audit must be an immutable M2 run artifact")
    audit = read_json(audit_path)
    extraction_path = manifests / "full-extraction.json"
    validation_path = manifests / "full-validation.json"
    extraction, validation = read_json(extraction_path), read_json(validation_path)
    if (audit.get("status") != "BLOCKED" or audit.get("training_executed") is not False
            or audit.get("m2_sealed_policy_outcomes_opened") is not False
            or audit.get("action_frequency_vs_native_20hz") != "UNRESOLVED"
            or audit.get("selection_sha256") != sha(manifests / "selection.json")
            or audit.get("extraction_sha256") != sha(extraction_path)
            or audit.get("validation_sha256") != sha(validation_path)
            or extraction.get("source_selection_sha256") != audit["selection_sha256"]
            or len(selection["episodes"]) != 3 or len(extraction["episodes"]) != 3):
        raise ValueError("B5 source audit or selected data identity changed")
    upstream, config, stats, checkpoint = source_policy(root, "grpo", args.checkpoint_root)
    if (selection["source_checkpoint"] != {key: checkpoint[key] for key in ("repo_id", "revision")}
            or sha_stats(stats) != sha_stats(read_json(manifests / "grpo-dataset_statistics.json")
                                          ["libero_130_no_noops_trajall"]["action"])):
        raise ValueError("B5 labels differ from pinned GRPO action statistics")
    by_index = {row["episode_index"]: row for row in selection["episodes"]}
    extracted = {row["episode_index"]: row for row in extraction["episodes"]}
    if set(by_index) != {450, 900, 1575} or set(extracted) != set(by_index):
        raise ValueError("B5 one-shot episode selection changed")
    for index, row in by_index.items():
        source = staging / row["source_file"]
        dest = Path(extracted[index]["selected_file"])
        if (source.is_symlink() or dest.is_symlink()
                or not dest.resolve().is_relative_to(selected_dir.resolve())
                or digest(source) != row["source_sha256"]
                or digest(dest) != extracted[index]["selected_sha256"]):
            raise ValueError("B5 source or selected bytes changed")
    # Recheck both exact full-trajectory matches against the already installed RLDS.
    import sys
    import tensorflow as tf
    import tensorflow_datasets as tfds
    expert = args.expert_root.resolve()
    sys.path.insert(0, str(expert))
    from experiments.fewshot_sft.prepare_dataset import episodes
    tf.config.set_visible_devices([], "GPU")
    match_specs = ((450, "libero_goal_no_noops", "libero_goal-train.tfrecord-00001-of-00016__10"),
                   (1575, "libero_spatial_no_noops", "libero_spatial-train.tfrecord-00014-of-00016__26"))
    match_evidence = []
    for index, name, episode_id in match_specs:
        table = pq.read_table(staging / by_index[index]["source_file"],
                              columns=["action", "observation.images.front"])
        target = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        source = expert / "data/data/modified_libero_rlds" / name / "1.0.0"
        builder = tfds.builder_from_directory(str(source))
        matched = False
        for found_id, episode in episodes(builder):
            if found_id != episode_id:
                continue
            actions = np.asarray([step["action"] for step in episode["steps"]], dtype=np.float32)
            if (actions.ndim != 2 or actions.shape[1] != 7
                    or actions.shape[0] < target.shape[0]
                    or not np.array_equal(actions[:len(target)], target)):
                raise ValueError("Existing native RLDS actions differ from B5 source")
            comparisons = []
            for t in (0, len(target) // 2, len(target) - 1):
                with Image.open(io.BytesIO(table["observation.images.front"][t].as_py()["bytes"])) as image:
                    front = np.asarray(image.convert("RGB"), dtype=np.int16)
                with Image.open(io.BytesIO(episode["steps"][t]["observation"]["image"])) as image:
                    nominal = np.asarray(image.convert("RGB"), dtype=np.int16)
                if front.shape != (256, 256, 3) or nominal.shape != (256, 256, 3):
                    raise ValueError("B5 source/nominal RGB shape mismatch")
                direct = float(np.abs(front - nominal).mean())
                rotated = float(np.abs(front[::-1, ::-1] - nominal).mean())
                if not direct < rotated:
                    raise ValueError("Exploratory RGB direction evidence changed")
                comparisons.append({"timestep": t, "direct_mae": direct, "rotated_mae": rotated})
            match_evidence.append({"episode_index": index, "rlds_episode_id": episode_id,
                                   "stride": 1, "start": 0, "max_action_error": 0,
                                   "rgb_orientation": "INFERRED_DIRECT", "comparisons": comparisons})
            matched = True
            break
        if not matched:
            raise ValueError("Pinned RLDS full-sequence action match unavailable")
    # The object episode is deliberately labeled inferred, never verified.
    if len(match_evidence) != 2:
        raise ValueError("Two exact source matches are required")
    readiness = {"schema": 1, "status": "PROVISIONAL_B5",
                 "strict_verified_gate": "unchanged_and_not_passed",
                 "prior_audit_status": audit["status"], "prior_audit_sha256": sha(audit_path),
                 "selection_sha256": sha(manifests / "selection.json"),
                 "extraction_sha256": sha(extraction_path),
                 "plan_sha256": sha(args.plan),
                 "exact_stride1_matches": match_evidence,
                 "object_episode_cadence": "INFERRED_FROM_SHARED_EXPORTER",
                 "rgb_orientation": "INFERRED_DIRECT_FROM_SIX_COMPARISONS",
                 "expert_success": "UNVERIFIED", "camera_geometry": "UNVERIFIED",
                 "evaluation_state_overlap": "UNVERIFIED",
                 "promotion": "forbidden_without_new_source_evidence"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (args.output.parent / "readiness.json").open("x") as stream:
        stream.write(json.dumps(readiness, indent=2, sort_keys=True, allow_nan=False) + "\n")
    samples = []
    for item in order:
        index, t = item["episode_index"], item["timestep"]
        row, entry = by_index[index], extracted[index]
        with np.load(entry["selected_file"], allow_pickle=False) as data:
            if (set(data.files) != {"rgb", "actions", "state"}
                    or data["rgb"].shape != (row["length"], 256, 256, 3)
                    or data["actions"].shape != (row["length"], 7)
                    or data["state"].shape != (row["length"], 8)):
                raise ValueError("Selected B5 data differs from native input contract")
            chunk, valid = chunk_labels(data["actions"], t)
            tokens = [token for action in chunk for token in encode_action(action, stats)]
            if len(tokens) != 56 or sum(valid) != 56:
                raise ValueError("Bounded B5 sample requires eight valid consecutive actions")
            samples.append({"rgb": data["rgb"][t].copy(), "state": data["state"][t].copy(),
                            "language": row["language"], "token_ids": tokens,
                            "valid_positions": valid, "episode_index": index, "timestep": t})
    torch.manual_seed(3101)
    policy = RLinfOFTAdapter.load(upstream, config)  # Always the original GRPO; never B3.
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with AttachedFTM(policy.model) as attached:
        if any(torch.count_nonzero(value).item() for value in attached.module.parameters()):
            raise ValueError("B5 FTM must start from zero gamma/beta")
        parameters = trainable_parameters(policy.model)
        if sum(value.numel() for value in parameters) != 4352:
            raise ValueError("B5 FTM trainable parameter count changed")
        base_versions = {name: value._version for name, value in policy.model.named_parameters()
                         if not value.requires_grad}
        optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0)
        optimizer.zero_grad(set_to_none=True)
        losses, norms, gradients = [], [], []
        for sample in samples:
            inputs = native_inputs(policy.model, torch.from_numpy(sample["rgb"]).unsqueeze(0),
                                   torch.from_numpy(sample["state"]).unsqueeze(0),
                                   [sample["language"]])
            tokens = torch.tensor([sample["token_ids"]], dtype=torch.long,
                                  device=inputs["input_ids"].device)
            valid = torch.tensor([sample["valid_positions"]], dtype=torch.bool, device=tokens.device)
            loss = supervised_forward(policy.model, inputs, tokens, valid)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite exploratory B5 masked CE")
            loss.backward()
            gradient = {name: float(torch.linalg.vector_norm(value.grad.detach()).cpu())
                        for name, value in attached.module.named_parameters()
                        if value.grad is not None and torch.isfinite(value.grad).all()}
            if set(gradient) != {"gamma", "beta"} or any(value <= 0 for value in gradient.values()):
                raise ValueError("Missing or zero B5 FTM gradient")
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if any(value._version != base_versions[name] for name, value in policy.model.named_parameters()
                   if name in base_versions):
                raise ValueError("Frozen GRPO base parameter changed")
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().cpu()))
            norms.append(float(norm.detach().cpu()))
            gradients.append(gradient)
        changes = {name: float(torch.linalg.vector_norm(value.detach().cpu()))
                   for name, value in attached.module.named_parameters()}
        if set(changes) != {"gamma", "beta"} or any(value <= 0 for value in changes.values()):
            raise ValueError("B5 adapter did not update")
        dataset = {"status": "PROVISIONAL_B5", "protocol": "exploratory_one_shot_camera",
                   "promotion": "forbidden_without_new_source_evidence",
                   "manifest_sha256": sha(manifests / "selection.json"),
                   "action_stats_sha256": sha_stats(stats),
                   "source_audit_sha256": sha(audit_path),
                   "exploratory_plan_sha256": sha(args.plan),
                   "readiness_evidence_sha256": sha(args.output.parent / "readiness.json"),
                   "exact_stride1_match_evidence": match_evidence,
                   "unmatched_episode_cadence": "INFERRED", "unmatched_episode_index": 900,
                   "camera_geometry": "UNVERIFIED", "success": "UNVERIFIED",
                   "evaluation_state_overlap": "UNVERIFIED",
                   "train_episodes": 3, "train_tasks": [by_index[i]["original_task"] for i in (450, 900, 1575)],
                   "source_files_sha256": {str(i): by_index[i]["source_sha256"] for i in by_index},
                   "selected_files_sha256": {str(i): extracted[i]["selected_sha256"] for i in extracted}}
        training = {"updates": 3, "gradient_steps": 3, "samples": 3,
                    "unique_demonstrations": 3, "valid_action_tokens": 168,
                    "sample_order": order, "losses": losses, "gradient_norms": norms,
                    "parameter_gradient_norms": gradients, "parameter_change_l2": changes,
                    "frozen_base_version_integrity": True, "optimizer": "AdamW",
                    "lr": 1e-4, "batch_size": 1, "grad_accum": 1,
                    "clip_grad_norm": 1.0, "seed": 3101, "selection": "last_update",
                    "trainable_parameters": sum(p.numel() for p in parameters),
                    "runtime_seconds": time.monotonic() - started,
                    "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated()}
        metadata = save_adapter(args.output, attached.module, checkpoint=checkpoint,
                                dataset=dataset, stats=stats, training=training)
        restored, loaded = load_adapter(args.output, expected_checkpoint=checkpoint)
        if (loaded != metadata or any(not torch.equal(value.detach().cpu(), restored.state_dict()[name])
                                       for name, value in attached.module.state_dict().items())):
            raise ValueError("Exploratory B5 adapter reload differs from saved state")
    print(json.dumps({"adapter": str(args.output), "status": "PROVISIONAL_B5",
                      "updates": 3, "trainable_parameters": training["trainable_parameters"],
                      "source_audit_sha256": dataset["source_audit_sha256"]}, indent=2))


def evaluate_r1(args):
    import time
    import numpy as np
    import torch

    from scripts.research.data.camera_pairs import load_arrays
    from scripts.research.data.validation import comparisons, verify_dataset
    from scripts.research.models.ftm import AttachedFTM
    from scripts.research.models.ftm_checkpoint import load_adapter

    upstream, config, _stats, checkpoint = source_policy(args.root, args.role, args.checkpoint_root)
    module, metadata = load_adapter(args.adapter, expected_checkpoint=checkpoint)
    if (args.role != "grpo" or metadata.get("status") != "PROVISIONAL"
            or metadata.get("dataset", {}).get("timing_status") != "INFERRED"
            or metadata.get("training", {}).get("updates") != 1000):
        raise ValueError("R1 offline diagnostic requires the trained provisional GRPO FTM")
    if not args.output.resolve().is_relative_to((args.root / "outputs/research/M2").resolve()):
        raise ValueError("M2 offline diagnostic output must be under outputs/research/M2")
    policy = RLinfOFTAdapter.load(upstream, config)
    dataset = verify_dataset(args.r1)
    inputs = {}
    for obs_id, observation in dataset["observations"].items():
        arrays = load_arrays(args.r1, observation["data"])
        inputs[obs_id] = (arrays["main_image_policy"], arrays["proprio_policy"], observation["language"])

    def infer():
        records = {}
        for obs_id, observation in dataset["observations"].items():
            rgb, state, language = inputs[obs_id]
            actions, result = policy.predict({"main_images": torch.from_numpy(rgb.copy()).unsqueeze(0),
                                              "states": torch.from_numpy(state.copy()).unsqueeze(0),
                                              "task_descriptions": [language]})
            action = actions[0].detach().cpu().numpy()
            tokens = result["forward_inputs"]["action_tokens"][0].detach().cpu().numpy()
            records[obs_id] = {"actions": action, "action_tokens": tokens,
                               "hash": array_hash(action)}
        return records

    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    frozen = infer()
    with AttachedFTM(policy.model, module=module) as _attached:
        adapted = infer()
    paired = []
    for obs_id, observation in dataset["observations"].items():
        left, right = frozen[obs_id], adapted[obs_id]
        delta = right["actions"].astype(np.float64) - left["actions"]
        paired.append({"observation_id": obs_id, "view": "nominal" if observation["camera_id"] == "canonical" else "Camera",
                       "input_sha256": observation["data"]["sha256"],
                       "frozen_action_sha256": left["hash"], "ftm_action_sha256": right["hash"],
                       "action_rms": float(np.sqrt(np.mean(delta ** 2))),
                       "token_disagreement_count": int(np.count_nonzero(left["action_tokens"] != right["action_tokens"]))})
    rows = comparisons(dataset, {"frozen_grpo": frozen, "grpo_ftm": adapted},
                       {"frozen_grpo": checkpoint["repo_id"], "grpo_ftm": metadata["adapter_sha256"]})
    report = {"status": "PROVISIONAL", "phase": "EVALUATED_OFFLINE", "timing_status": "INFERRED",
              "scope": "exposed R1 observations; paired native action diagnostic; no success-rate claim",
              "checkpoint": {key: checkpoint[key] for key in ("repo_id", "revision", "config_sha256")},
              "adapter_sha256": metadata["adapter_sha256"], "r1_dataset_sha256": sha(args.r1 / "dataset.json"),
              "observations": paired, "camera_pairs": rows,
              "compute": {"policy_queries_per_arm": len(dataset["observations"]),
                          "runtime_seconds": time.monotonic() - started,
                          "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated()}}
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "observations": len(paired),
                      "pairs_per_arm": len(rows) // 2,
                      "scope": "offline action diagnostic; no success-rate claim"}))


def verify_integration(args):
    """Run one immutable, synthetic-input FTM Gate B probe on a real checkpoint."""
    import gc
    import traceback
    import torch

    from scripts.research.core.artifacts import create_run, write_json
    from scripts.research.models.ftm_integration import probe_ftm

    if args.role != "grpo":
        raise ValueError("The first bounded Gate B probe is frozen to GRPO FTM")
    out = create_run(args.root, args.run_id, stage="M2")
    status = {"stage": "M2-Gate-B", "status": "FAIL", "role": args.role,
              "adapter": "ftm", "updates": 0}
    policy = None
    try:
        upstream, config, stats, checkpoint = source_policy(args.root, args.role, args.checkpoint_root)
        policy = RLinfOFTAdapter.load(upstream, config)
        probe_ftm(policy, checkpoint, stats, out)
        status["status"] = "VERIFIED"
        status["integration_sha256"] = sha(out / "integration.json")
    except BaseException as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        (out / "error.log").write_text(traceback.format_exc())
    finally:
        del policy
        gc.collect()
        if torch.cuda.is_available():
            status["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            torch.cuda.empty_cache()
        write_json(out / "status.json", status)
    print(json.dumps({"run": str(out), "status": status["status"],
                      "error": status.get("error")}, indent=2))
    if status["status"] != "VERIFIED":
        raise SystemExit(1)


def verify_fla_integration(args):
    """Run one bounded real-model SigLIP MLP-only FLA probe."""
    import gc
    import traceback
    import torch

    from scripts.research.core.artifacts import create_run, write_json
    from scripts.research.models.fla import frozen_target_names
    from scripts.research.models.fla_integration import probe_fla

    if args.role != "grpo":
        raise ValueError("First FLA real-model probe is frozen to GRPO")
    out = create_run(args.root, args.run_id, stage="M2")
    status = {"stage": "M2-FLA-Gate-B", "status": "FAIL", "role": args.role,
              "adapter": "fla", "updates": 0, "scope": "RLinf SigLIP MLP-only engineering"}
    policy = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("FLA integration requires CUDA")
        free, total = torch.cuda.mem_get_info()
        status["free_cuda_bytes_before"] = free
        status["total_cuda_bytes"] = total
        if free < 20_000_000_000:
            raise RuntimeError("At least 20 GB free CUDA memory required for the bounded FLA probe")
        upstream, config, stats, checkpoint = source_policy(args.root, args.role, args.checkpoint_root)
        plan = read_json(args.root / "configs/research/m2_baselines.json")
        target_path = args.root / plan["schedule"]["fla_target_manifest"]
        targets = frozen_target_names(args.root, target_path, rank=plan["schedule"]["fla_rank"])
        policy = RLinfOFTAdapter.load(upstream, config)
        probe_fla(policy, checkpoint, stats, targets, out)
        status["status"] = "VERIFIED"
        status["integration_sha256"] = sha(out / "integration.json")
        status["target_manifest_sha256"] = sha(target_path)
    except BaseException as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        (out / "error.log").write_text(traceback.format_exc())
    finally:
        del policy
        gc.collect()
        if torch.cuda.is_available():
            status["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            torch.cuda.empty_cache()
        write_json(out / "status.json", status)
    print(json.dumps({"run": str(out), "status": status["status"],
                      "error": status.get("error")}, indent=2))
    if status["status"] != "VERIFIED":
        raise SystemExit(1)


def build_provisional_manifest(args):
    from scripts.research.data.expert_rlds import provisional_baseline_manifest, sha_stats

    _upstream, _config, stats, _checkpoint = source_policy(args.root, "grpo", args.checkpoint_root)
    plan = read_json(args.root / "configs/research/m2_baselines.json")
    schedule = plan["schedule"]
    if not args.output.resolve().is_relative_to((args.root / "outputs/research/M2").resolve()):
        raise ValueError("Provisional manifest must be under outputs/research/M2")
    if (schedule["max_updates"] != 1000 or schedule["seed"] != 3101
            or schedule["batch_size"] != 1 or schedule["gradient_accumulation"] != 1):
        raise ValueError("Frozen first-experiment schedule changed")
    manifest = provisional_baseline_manifest(
        args.expert_root,
        {"reference_source_code": args.reference_source_code,
         "nine_episode_lag_diagnostic": args.lag_diagnostic},
        stats_sha256=sha_stats(stats), count=1000, seed=3101)
    with args.output.open("x") as stream:
        stream.write(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": "PROVISIONAL", "manifest": str(args.output),
                      "samples": len(manifest["sample_order"])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "train-nominal", "train-adapter", "evaluate-r1", "verify-integration",
                 "verify-fla-integration",
                 "build-provisional-manifest"):
        command = commands.add_parser(name)
        command.add_argument("--root", type=Path, default=ROOT)
        command.add_argument("--role", choices=("sft", "grpo"), required=name != "build-provisional-manifest")
        command.add_argument("--checkpoint-root", type=Path, required=True)
        command.add_argument("--output", type=Path, required=name not in ("preflight", "verify-integration", "verify-fla-integration"))
        if name == "build-provisional-manifest":
            command.add_argument("--expert-root", type=Path, required=True)
            command.add_argument("--reference-source-code", type=Path, required=True)
            command.add_argument("--lag-diagnostic", type=Path, required=True)
        if name in ("verify-integration", "verify-fla-integration"):
            command.add_argument("--run-id", required=True)
        if name in ("preflight", "train-nominal"):
            command.add_argument("--expert-root", type=Path, required=True)
            command.add_argument("--suite", choices=tuple(SUITES), required=True)
            command.add_argument("--timing-evidence", type=Path, required=True)
            command.add_argument("--split", type=Path, required=True)
        if name == "train-nominal":
            command.add_argument("--max-updates", type=int, required=True)
            command.add_argument("--lr", type=float, default=1e-4)
            command.add_argument("--seed", type=int, default=3101)
        if name == "train-adapter":
            command.add_argument("--arm", choices=tuple(f"B{i}" for i in range(2, 10)), required=True)
            command.add_argument("--plan", type=Path, default=ROOT / "configs/research/m2_baselines.json")
            command.add_argument("--adapter", choices=("ftm", "fla"), required=True)
            command.add_argument("--protocol", choices=("source_only", "one_shot_camera", "provisional_baseline"), required=True)
            command.add_argument("--expert-root", type=Path)
            command.add_argument("--suite", choices=tuple(SUITES))
            command.add_argument("--timing-evidence", type=Path)
            command.add_argument("--split", type=Path)
            command.add_argument("--dataset-manifest", type=Path)
            command.add_argument("--source-manifest", type=Path)
            command.add_argument("--bounded-test", action="store_true")
            command.add_argument("--bounded-evidence", type=Path)
            command.add_argument("--integration-evidence", type=Path, required=True)
            command.add_argument("--max-updates", type=int, required=True)
            command.add_argument("--lr", type=float, default=1e-4)
            command.add_argument("--seed", type=int, default=3101)
            command.add_argument("--rank", type=int, default=16)
            command.add_argument("--grad-accum", type=int, default=1)
            command.add_argument("--clip-grad-norm", type=float, default=1.0)
        if name == "evaluate-r1":
            command.add_argument("--adapter", type=Path, required=True)
            command.add_argument("--r1", type=Path, required=True)
    b5 = commands.add_parser("train-b5-exploratory")
    b5.add_argument("--root", type=Path, default=ROOT)
    b5.add_argument("--checkpoint-root", type=Path, required=True)
    b5.add_argument("--expert-root", type=Path, required=True)
    b5.add_argument("--plan", type=Path, default=ROOT / "configs/research/m2_b5_exploratory.json")
    b5.add_argument("--audit", type=Path, required=True)
    b5.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build-provisional-manifest":
        build_provisional_manifest(args)
    elif args.command == "preflight":
        _upstream, _config, _stats, checkpoint, dataset = nominal_preflight(args)
        print(json.dumps({"checkpoint": checkpoint, "dataset": dataset}, indent=2))
    elif args.command == "train-nominal":
        parser.error("Legacy train-nominal lacks the M2 real-model gate; use train-adapter")
    elif args.command == "train-adapter":
        if (args.max_updates <= 0 or args.grad_accum <= 0 or args.rank <= 0
                or not 0 < args.lr < 1 or args.clip_grad_norm <= 0):
            parser.error("Invalid optimizer, rank or update configuration")
        if args.protocol in {"source_only", "provisional_baseline"} and not args.source_manifest:
            parser.error("Nominal training needs a three-suite source manifest")
        if args.protocol == "one_shot_camera" and not args.dataset_manifest:
            parser.error("One-shot training needs a verified dataset manifest")
        if args.protocol == "provisional_baseline":
            import traceback
            if args.output.exists():
                raise FileExistsError(args.output)
            try:
                train_adapter(args)
            except BaseException as exc:
                if not args.output.exists():
                    args.output.mkdir(parents=True, exist_ok=False)
                failure = args.output / "failure.json"
                if not failure.exists():
                    with failure.open("x") as stream:
                        stream.write(json.dumps({"status": "PROVISIONAL", "result": "FAILED",
                                                 "error": f"{type(exc).__name__}: {exc}",
                                                 "traceback": traceback.format_exc()}, indent=2) + "\n")
                raise
        else:
            train_adapter(args)
    elif args.command == "train-b5-exploratory":
        import traceback
        try:
            train_b5_exploratory(args)
        except BaseException as exc:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            failure = args.output.parent / "failure.json"
            if not failure.exists():
                with failure.open("x") as stream:
                    stream.write(json.dumps({"status": "PROVISIONAL_B5", "result": "FAILED",
                                             "error": f"{type(exc).__name__}: {exc}",
                                             "traceback": traceback.format_exc()}, indent=2) + "\n")
            raise
    elif args.command == "verify-integration":
        verify_integration(args)
    elif args.command == "verify-fla-integration":
        verify_fla_integration(args)
    else:
        evaluate_r1(args)


if __name__ == "__main__":
    main()
