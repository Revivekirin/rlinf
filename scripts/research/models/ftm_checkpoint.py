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
    for key in ("dataset_name", "source_revision", "source_files_sha256", "audit_sha256",
                "timing_sha256", "split_sha256", "camera"):
        if not dataset.get(key):
            raise ValueError(f"Missing dataset provenance: {key}")
    if dataset["camera"] != "nominal":
        raise ValueError("Shifted-camera FTM training is not authorized by this data path")
    directory.mkdir(parents=True)
    torch.save({key: value.detach().cpu() for key, value in module.state_dict().items()},
               directory / "adapter.pt")
    metadata = {
        "schema": 1, "architecture": {"boundary": "vision_backbone:fused_output",
                                     "patches": PATCHES, "width": FUSED_WIDTH,
                                     "action_slots": 56, "action_vocab": [31744, 32000]},
        "checkpoint": checkpoint, "dataset": dataset, "action_stats": stats,
        "training": training, "adapter_sha256": sha(directory / "adapter.pt"),
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def load_adapter(directory, *, expected_checkpoint=None):
    """Load the adapter only after checking its metadata and tensor shapes."""
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata.get("schema") != 1 or metadata["architecture"] != {
        "boundary": "vision_backbone:fused_output", "patches": PATCHES, "width": FUSED_WIDTH,
        "action_slots": 56, "action_vocab": [31744, 32000],
    }:
        raise ValueError("Incompatible FTM checkpoint architecture")
    if expected_checkpoint is not None and any(
        metadata["checkpoint"].get(key) != expected_checkpoint.get(key)
        for key in ("repo_id", "revision")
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
