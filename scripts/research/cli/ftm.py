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
        "dataset_name": SUITES[args.suite], "source_revision": SOURCE_REVISION,
        "source_files_sha256": audit["source"]["source_files_sha256"],
        "audit_sha256": sha(args.expert_root / "outputs/dataset_analysis/trajectory_data" / f"{args.suite}.json"),
        "timing_sha256": sha(args.timing_evidence), "split_sha256": sha(args.split),
        "camera": "nominal", "train_episodes": len(selected),
        "train_tasks": sorted({rows[episode_id]["task"] for episode_id in selected}),
    }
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


def evaluate_r1(args):
    import torch

    from scripts.research.data.camera_pairs import load_arrays
    from scripts.research.data.validation import comparisons, verify_dataset
    from scripts.research.models.ftm import AttachedFTM
    from scripts.research.models.ftm_checkpoint import load_adapter

    upstream, config, _stats, checkpoint = source_policy(args.root, args.role, args.checkpoint_root)
    module, metadata = load_adapter(args.adapter, expected_checkpoint=checkpoint)
    policy = RLinfOFTAdapter.load(upstream, config)
    dataset = verify_dataset(args.r1)
    records = {}
    with AttachedFTM(policy.model, module=module) as _attached:
        for obs_id, observation in dataset["observations"].items():
            arrays = load_arrays(args.r1, observation["data"])
            rgb = torch.from_numpy(arrays["main_image_policy"].copy()).unsqueeze(0)
            states = torch.from_numpy(arrays["proprio_policy"].copy()).unsqueeze(0)
            actions, result = policy.predict({"main_images": rgb, "states": states,
                                              "task_descriptions": [observation["language"]]})
            action = actions[0].detach().cpu().numpy()
            tokens = result["forward_inputs"]["action_tokens"][0].detach().cpu().numpy()
            records[obs_id] = {"actions": action, "action_tokens": tokens,
                               "hash": array_hash(action)}
    rows = comparisons(dataset, {"ftm": records}, {"ftm": checkpoint["repo_id"]})
    report = {"scope": "R1 offline native inference; no success-rate claim",
              "adapter_sha256": metadata["adapter_sha256"], "pairs": rows}
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "pairs": len(rows)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "train-nominal", "evaluate-r1"):
        command = commands.add_parser(name)
        command.add_argument("--root", type=Path, default=ROOT)
        command.add_argument("--role", choices=("sft", "grpo"), required=True)
        command.add_argument("--checkpoint-root", type=Path, required=True)
        command.add_argument("--output", type=Path, required=name != "preflight")
        if name != "evaluate-r1":
            command.add_argument("--expert-root", type=Path, required=True)
            command.add_argument("--suite", choices=tuple(SUITES), required=True)
            command.add_argument("--timing-evidence", type=Path, required=True)
            command.add_argument("--split", type=Path, required=True)
        if name == "train-nominal":
            command.add_argument("--max-updates", type=int, required=True)
            command.add_argument("--lr", type=float, default=1e-4)
            command.add_argument("--seed", type=int, default=3101)
        if name == "evaluate-r1":
            command.add_argument("--adapter", type=Path, required=True)
            command.add_argument("--r1", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "preflight":
        _upstream, _config, _stats, checkpoint, dataset = nominal_preflight(args)
        print(json.dumps({"checkpoint": checkpoint, "dataset": dataset}, indent=2))
    elif args.command == "train-nominal":
        if args.max_updates <= 0 or not 0 < args.lr < 1:
            parser.error("max-updates and lr must be positive and bounded")
        train(args)
    else:
        evaluate_r1(args)


if __name__ == "__main__":
    main()
