"""Adapter-only checkpoint and source-bound metadata for FTM."""

import json
from pathlib import Path

import torch

from scripts.common.integrity import sha
from scripts.research.models.ftm import FUSED_WIDTH, PATCHES, FeatureTokenModulation


def save_adapter(directory, module, *, checkpoint, dataset, stats, training):
    """Write exactly the two FTM tensors and their immutable run provenance."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    if not isinstance(module, FeatureTokenModulation) or module.gamma.numel() != FUSED_WIDTH:
        raise ValueError("Expected the pinned 2176-channel FTM")
    for key in ("repo_id", "revision", "path"):
        if not checkpoint.get(key):
            raise ValueError(f"Missing source checkpoint identity: {key}")
    protocol = dataset.get("protocol", "source_only")
    if protocol == "source_only":
        required = (("dataset_name", "source_revision", "sources", "sample_order_sha256",
                     "manifest_sha256", "camera") if dataset.get("sources") else
                    ("dataset_name", "source_revision", "source_files_sha256", "audit_sha256",
                     "timing_sha256", "split_sha256", "camera"))
        for key in required:
            if not dataset.get(key):
                raise ValueError(f"Missing dataset provenance: {key}")
        if dataset["camera"] != "nominal":
            raise ValueError("Source-only FTM must use nominal camera data")
    elif protocol == "one_shot_camera":
        if not dataset.get("manifest_sha256") or not dataset.get("action_stats_sha256"):
            raise ValueError("One-shot FTM needs verified manifest and action statistics")
    elif protocol == "integration_probe":
        if dataset.get("input") != "synthetic_zero_rgb" or training.get("updates") != 0:
            raise ValueError("Integration probe must use synthetic input and zero updates")
    elif protocol == "provisional_baseline":
        if (dataset.get("status") != "PROVISIONAL" or dataset.get("timing_status") != "INFERRED"
                or dataset.get("promotion") != "forbidden_without_new_evidence"
                or not all(dataset.get(key) for key in ("manifest_sha256", "action_stats_sha256",
                                                    "sample_order_sha256", "sources", "evidence"))):
            raise ValueError("Incomplete provisional source and timing provenance")
    elif protocol == "exploratory_one_shot_camera":
        if (dataset.get("status") != "PROVISIONAL_B5"
                or dataset.get("promotion") != "forbidden_without_new_source_evidence"
                or dataset.get("unmatched_episode_cadence") != "INFERRED"
                or not all(dataset.get(key) for key in ("manifest_sha256", "action_stats_sha256",
                                                    "source_audit_sha256", "exploratory_plan_sha256",
                                                    "readiness_evidence_sha256",
                                                    "exact_stride1_match_evidence"))):
            raise ValueError("Incomplete exploratory B5 source and timing provenance")
    else:
        raise ValueError("Unknown FTM training protocol")
    directory.mkdir(parents=True)
    torch.save({key: value.detach().cpu() for key, value in module.state_dict().items()},
               directory / "adapter.pt")
    metadata = {
        "schema": 1 if protocol == "source_only" else 2, "adapter": "ftm",
        "architecture": {"boundary": "vision_backbone:fused_output",
                                     "patches": PATCHES, "width": FUSED_WIDTH,
                                     "action_slots": 56, "action_vocab": [31744, 32000]},
        "checkpoint": checkpoint, "dataset": dataset, "action_stats": stats,
        "training": training, "adapter_sha256": sha(directory / "adapter.pt"),
    }
    if protocol in {"provisional_baseline", "exploratory_one_shot_camera"}:
        metadata["status"] = "PROVISIONAL"
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def load_adapter(directory, *, expected_checkpoint=None):
    """Load the adapter only after checking its metadata and tensor shapes."""
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata.get("schema") not in (1, 2) or metadata["architecture"] != {
        "boundary": "vision_backbone:fused_output", "patches": PATCHES, "width": FUSED_WIDTH,
        "action_slots": 56, "action_vocab": [31744, 32000],
    }:
        raise ValueError("Incompatible FTM checkpoint architecture")
    if expected_checkpoint is not None and any(
        metadata["checkpoint"].get(key) != expected_checkpoint.get(key)
        for key in ("repo_id", "revision", "config_sha256", "dataset_statistics_sha256",
                    "upstream_commit", "model_source_sha256") if key in expected_checkpoint
    ):
        raise ValueError("Adapter source checkpoint identity mismatch")
    if sha(directory / "adapter.pt") != metadata["adapter_sha256"]:
        raise ValueError("Adapter tensor digest mismatch")
    state = torch.load(directory / "adapter.pt", map_location="cpu", weights_only=True)
    if set(state) != {"gamma", "beta"} or any(value.shape != (FUSED_WIDTH,) for value in state.values()):
        raise ValueError("Adapter checkpoint must contain only gamma and beta")
    module = FeatureTokenModulation()
    module.load_state_dict(state, strict=True)
    return module, metadata


def save_fla_adapter(directory, module, *, checkpoint, dataset, stats, training):
    """Save only SigLIP low-rank matrices and their source-bound configuration."""
    from scripts.research.models.fla import FeatureLinearAdaptation

    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    if not isinstance(module, FeatureLinearAdaptation):
        raise ValueError("Expected FeatureLinearAdaptation")
    if not all(checkpoint.get(key) for key in ("repo_id", "revision", "config_sha256", "dataset_statistics_sha256")):
        raise ValueError("Incomplete source checkpoint provenance")
    if not dataset.get("protocol") or not dataset.get("manifest_sha256"):
        raise ValueError("FLA requires a sealed, hashed dataset manifest")
    if dataset["protocol"] == "provisional_baseline" and (
            dataset.get("status") != "PROVISIONAL" or dataset.get("timing_status") != "INFERRED"
            or dataset.get("promotion") != "forbidden_without_new_evidence"
            or not dataset.get("action_stats_sha256")):
        raise ValueError("FLA provisional source provenance is incomplete")
    directory.mkdir(parents=True)
    torch.save({key: value.detach().cpu() for key, value in module.state_dict().items()},
               directory / "adapter.pt")
    metadata = {
        "schema": 2, "adapter": "fla",
        "architecture": {"targets": list(module.targets), "rank": module.rank,
                         "alpha": {name: module.update(name).alpha for name in module.targets},
                         "dimensions": {name: [list(module.update(name).A.shape),
                                               list(module.update(name).B.shape)] for name in module.targets}},
        "checkpoint": checkpoint, "dataset": dataset, "action_stats": stats,
        "training": training, "adapter_sha256": sha(directory / "adapter.pt"),
    }
    if dataset["protocol"] == "provisional_baseline":
        metadata["status"] = "PROVISIONAL"
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def load_fla_adapter(directory, model, *, expected_checkpoint=None):
    """Validate target inventory, tensor shapes, digest and source provenance."""
    from scripts.research.models.fla import FeatureLinearAdaptation, siglip_mlp_targets

    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata.get("schema") != 2 or metadata.get("adapter") != "fla":
        raise ValueError("Incompatible FLA checkpoint")
    if expected_checkpoint is not None and any(
        metadata["checkpoint"].get(key) != expected_checkpoint.get(key)
        for key in ("repo_id", "revision", "config_sha256", "dataset_statistics_sha256",
                    "upstream_commit", "model_source_sha256") if key in expected_checkpoint
    ):
        raise ValueError("FLA source checkpoint identity mismatch")
    if sha(directory / "adapter.pt") != metadata["adapter_sha256"]:
        raise ValueError("FLA tensor digest mismatch")
    inventory = siglip_mlp_targets(model)
    architecture = metadata["architecture"]
    targets = architecture["targets"]
    if not isinstance(targets, list) or not targets or len(targets) != len(set(targets)) or set(targets) - set(inventory):
        raise ValueError("Invalid FLA target list")
    alpha = architecture.get("alpha")
    if not isinstance(alpha, dict) or set(alpha) != set(targets) or len(set(alpha.values())) != 1:
        raise ValueError("Invalid FLA scaling metadata")
    module = FeatureLinearAdaptation({name: inventory[name] for name in targets},
                                     rank=architecture["rank"], alpha=next(iter(alpha.values())))
    expected = {name: [list(module.update(name).A.shape), list(module.update(name).B.shape)] for name in module.targets}
    if architecture["dimensions"] != expected:
        raise ValueError("FLA target dimensions differ from checkpoint")
    state = torch.load(directory / "adapter.pt", map_location="cpu", weights_only=True)
    if set(state) != set(module.state_dict()) or any(state[key].shape != value.shape for key, value in module.state_dict().items()):
        raise ValueError("FLA state has missing or unexpected tensors")
    module.load_state_dict(state, strict=True)
    return module, metadata
