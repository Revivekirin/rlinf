"""Scoped low-rank adaptation of the audited SigLIP ViT MLP linears."""

import re
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.common.integrity import sha


SIGLIP_MLP = re.compile(r"^vision_backbone\.fused_featurizer\.blocks\.(\d+)\.mlp\.(fc[12])$")
SIGLIP_BLOCKS = 27
SIGLIP_WIDTH = 1152
SIGLIP_MLP_WIDTH = 4304


def frozen_target_names(root, manifest_path, *, rank):
    """Authenticate the explicit RLinf-specific target list against R0 shapes."""
    root = Path(root).resolve()
    manifest = json.loads(Path(manifest_path).read_text())
    if (manifest.get("schema") != 1 or manifest.get("name") != "rlinf_siglip_mlp_fla_r16"
            or manifest.get("rank") != rank or manifest.get("alpha") != rank
            or manifest.get("trainable_parameters") != 4713984):
        raise ValueError("Unsupported frozen RLinf FLA target specification")
    inventory = root / manifest["inventory_path"]
    if sha(inventory) != manifest["inventory_sha256"]:
        raise ValueError("R0 SigLIP target inventory changed")
    recorded = json.loads(inventory.read_text())["modules"]["vision.fused"]["parameters"]
    shapes = {entry["path"].removesuffix(".weight"): entry["shape"] for entry in recorded
              if entry["path"].endswith(".weight")}
    targets = manifest["targets"]
    names = [entry["name"] for entry in targets]
    if (len(names) != 54 or len(set(names)) != 54
            or any(not SIGLIP_MLP.fullmatch(name) or shapes.get(name) != entry["weight_shape"]
                   for name, entry in zip(names, targets))
            or sum(rank * sum(entry["weight_shape"]) for entry in targets) != 4713984):
        raise ValueError("FLA targets differ from the recorded R0 linear modules")
    return tuple(sorted(names))


def siglip_mlp_targets(model):
    """Resolve the 54 targets observed in the pinned R0 SigLIP inventory."""
    modules = dict(model.named_modules())
    targets = {}
    for name, module in modules.items():
        match = SIGLIP_MLP.fullmatch(name)
        if match is None:
            continue
        expected = ((SIGLIP_MLP_WIDTH, SIGLIP_WIDTH) if match[2] == "fc1"
                    else (SIGLIP_WIDTH, SIGLIP_MLP_WIDTH))
        if not isinstance(module, nn.Linear) or tuple(module.weight.shape) != expected:
            raise ValueError(f"SigLIP linear differs from R0 inventory: {name}")
        targets[name] = module
    expected_names = {
        f"vision_backbone.fused_featurizer.blocks.{block}.mlp.fc{layer}"
        for block in range(SIGLIP_BLOCKS) for layer in (1, 2)
    }
    if set(targets) != expected_names:
        raise ValueError("SigLIP MLP inventory is incomplete or differs from pinned R0")
    return targets


class LowRankUpdate(nn.Module):
    def __init__(self, in_features, out_features, rank=16, alpha=None):
        super().__init__()
        if rank <= 0 or rank > min(in_features, out_features):
            raise ValueError("Invalid FLA rank")
        self.rank = rank
        self.alpha = float(rank if alpha is None else alpha)
        self.A = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)

    def forward(self, inputs):
        a = self.A.to(dtype=inputs.dtype)
        b = self.B.to(dtype=inputs.dtype)
        return F.linear(F.linear(inputs, a), b) * (self.alpha / self.rank)


class FeatureLinearAdaptation(nn.Module):
    def __init__(self, targets, rank=16, alpha=None):
        super().__init__()
        self.targets = tuple(sorted(targets))
        if not self.targets:
            raise ValueError("FLA requires explicit SigLIP linear targets")
        self.updates = nn.ModuleDict({
            name.replace(".", "__"): LowRankUpdate(layer.in_features, layer.out_features, rank, alpha)
            for name, layer in sorted(targets.items())
        })
        self.rank = rank

    def update(self, name):
        return self.updates[name.replace(".", "__")]


class AttachedFLA:
    """Freeze the base and attach additive hooks to the pinned SigLIP linears."""

    def __init__(self, model, module=None, *, freeze_base=True, rank=16, targets=None):
        if hasattr(model, "fla") or hasattr(model, "ftm"):
            raise ValueError("Policy already has an adapter")
        inventory = siglip_mlp_targets(model)
        selected = tuple(sorted(inventory if targets is None else targets))
        if not selected or set(selected) - set(inventory):
            raise ValueError("FLA targets must be audited SigLIP MLP linears")
        self.model = model
        self.module = module if module is not None else FeatureLinearAdaptation(
            {name: inventory[name] for name in selected}, rank=rank)
        if not isinstance(self.module, FeatureLinearAdaptation) or self.module.targets != selected:
            raise ValueError("FLA module and runtime target inventory differ")
        for name in selected:
            update = self.module.update(name)
            layer = inventory[name]
            if tuple(update.A.shape) != (self.module.rank, layer.in_features) or tuple(update.B.shape) != (layer.out_features, self.module.rank):
                raise ValueError(f"FLA tensor shape differs from target: {name}")
        self._parameter_flags = [(p, p.requires_grad) for p in model.parameters()]
        self._module_flags = [(part, part.training) for part in model.modules()]
        self.handles = []
        try:
            if freeze_base:
                model.requires_grad_(False)
                model.eval()
            self.module.to(device=next(model.parameters()).device)
            self.module.requires_grad_(True)
            model.add_module("fla", self.module)
            for name in selected:
                update = self.module.update(name)
                self.handles.append(inventory[name].register_forward_hook(
                    lambda _layer, inputs, output, update=update: output + update(inputs[0])
                ))
        except BaseException:
            self.close()
            raise

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        if hasattr(self.model, "fla"):
            delattr(self.model, "fla")
        for parameter, flag in self._parameter_flags:
            parameter.requires_grad_(flag)
        for part, training in self._module_flags:
            part.training = training

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def trainable_parameters(model):
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not parameters or any(not re.fullmatch(r"fla\.updates\.[^.]+\.[AB]", name) for name, _ in parameters):
        raise ValueError("Only FLA A/B matrices may be trainable")
    return [p for _, p in parameters]
