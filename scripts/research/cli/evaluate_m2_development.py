"""Evaluate a provisional GRPO+FTM adapter on exposed R1/R2 cases only."""

import argparse
import copy
import json
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
SOURCE_MANIFEST = "configs/research/m2_dev_gateb_grpo_v1.json"
SOURCE_SHA256 = "c50ea06a3afce34a4ac49dfcdc19901f0bebc3a104dd58088253cf969349e2ce"


def evaluate(root, run_id, adapter_directory, source_manifest, checkpoint_root, assets):
    import torch

    from scripts.common.integrity import sha
    from scripts.research.core.artifacts import write_json
    from scripts.research.cli.ftm import source_policy
    from scripts.research.data.expert_rlds import verify_provisional_baseline_manifest
    from scripts.research.environments.libero import environment_factory
    from scripts.research.experiments.closed_loop import run_m2_adapter_episodes
    from scripts.research.metrics.outcomes import paired_m2_arms
    from scripts.research.models.checkpoint import read_json
    from scripts.research.models.ftm_checkpoint import load_adapter
    from scripts.research.models.rlinf_oft import RLinfOFTAdapter

    root = Path(root).resolve()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
        raise ValueError("Run ID must be one path component")
    m2 = root / "outputs/research/M2"
    source_path = root / SOURCE_MANIFEST
    frozen = read_json(source_path)
    if (sha(source_path) != SOURCE_SHA256
            or frozen.get("protocol") != "development_diagnostic"
            or frozen.get("role") != "grpo" or frozen.get("adapter_directory") is not None
            or len(frozen.get("cases", {})) != 2
            or {case["view"] for case in frozen["cases"].values()} != {"id", "ood"}):
        raise ValueError("Expected the sealed, exposed R1/R2 GRPO diagnostic pair")
    upstream, config, stats, checkpoint = source_policy(root, "grpo", checkpoint_root)
    if any(frozen["checkpoint"].get(key) != checkpoint[key] for key in ("repo_id", "revision")):
        raise ValueError("Development cases use a different GRPO checkpoint")
    manifest = verify_provisional_baseline_manifest(source_manifest, stats)
    metadata_path = Path(adapter_directory).resolve() / "metadata.json"
    _module, metadata = load_adapter(adapter_directory, expected_checkpoint=checkpoint)
    if (metadata.get("status") != "PROVISIONAL"
            or metadata["dataset"].get("protocol") != "provisional_baseline"
            or metadata["dataset"].get("timing_status") != "INFERRED"
            or metadata["dataset"].get("manifest_sha256") != sha(source_manifest)
            or metadata["dataset"].get("sample_order_sha256") != manifest["sample_order_sha256"]
            or metadata["training"].get("updates") != 1000
            or metadata["training"].get("trainable_parameters") != 4352
            or metadata["training"].get("selection") != "last_update"):
        raise ValueError("Expected the frozen, trained provisional GRPO FTM adapter")
    adapted = copy.deepcopy(frozen)
    adapted["adapter_directory"] = str(Path(adapter_directory).resolve())
    adapted["adapter_metadata_sha256"] = sha(metadata_path)
    source = read_json(root / frozen["case_source_manifest"])
    r1 = root / "outputs/research/R1" / source["r1"]
    dataset = read_json(r1 / "dataset.json")
    result = {}
    with TemporaryDirectory(prefix="m2-development-") as staging:
        open_case = environment_factory(root, assets, staging, r1, dataset)
        policy = RLinfOFTAdapter.load(upstream, config)
        for label, selected in (("frozen", frozen), ("ftm", adapted)):
            output = m2 / f"{run_id}-{label}"
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            state = run_m2_adapter_episodes(output, selected, open_case, policy, max_units=2)
            if state["status"] != "COMPLETE":
                raise ValueError(f"Incomplete {label} development evaluation")
            records = [read_json(path / "status.json") for path in sorted((output / "episodes").iterdir())]
            result[label] = {"records": records, "output": str(output),
                             "invocation_runtime_seconds": time.monotonic() - start,
                             "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
                             "executed_steps": sum(row["steps"] for row in records),
                             "policy_queries": sum(len(row["query_inputs"]) for row in records)}
    paired = paired_m2_arms(result["frozen"]["records"], result["ftm"]["records"])
    summary = {"status": "PROVISIONAL", "phase": "EVALUATED",
               "scope": "exposed R1/R2 development diagnostic; no final generalization claim",
               "timing_status": "INFERRED", "adapter_metadata_sha256": sha(metadata_path),
               "source_manifest_sha256": sha(source_manifest),
               "arms": {label: {key: value for key, value in row.items() if key != "records"}
                        for label, row in result.items()},
               "paired": paired,
               "success_rates": {view: {"frozen": row["frozen_success"] / row["n"],
                                        "ftm": row["adapted_success"] / row["n"]}
                                 for view, row in paired.items()}}
    out = m2 / f"{run_id}-comparison"
    out.mkdir(exist_ok=False)
    write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--adapter-directory", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.run_id, args.adapter_directory,
                              args.source_manifest, args.checkpoint_root, args.assets), indent=2))


if __name__ == "__main__":
    main()
