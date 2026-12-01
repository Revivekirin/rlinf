"""Trainable modulation at the pinned fused OpenVLA-OFT vision boundary."""

import torch
from torch import nn


FUSED_WIDTH = 2176
PATCHES = 256


class FeatureTokenModulation(nn.Module):
    def __init__(self, width=FUSED_WIDTH):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(width, dtype=torch.float32))
        self.beta = nn.Parameter(torch.zeros(width, dtype=torch.float32))

    def forward(self, features):
        if features.ndim != 3 or features.shape[-1] != self.gamma.numel():
            raise ValueError("FTM expects [batch, patches, fused_width] features")
        gamma = self.gamma.to(dtype=features.dtype)
        beta = self.beta.to(dtype=features.dtype)
        return features * (1 + gamma) + beta


class AttachedFTM:
    """Own the trainable module and its one output-replacement hook."""

    def __init__(self, model, module=None, *, freeze_base=True):
        if hasattr(model, "ftm") or hasattr(model, "fla"):
            raise ValueError("Policy already has an adapter module")
        if not getattr(model.config, "use_fused_vision_backbone", False):
            raise ValueError("FTM requires the pinned fused vision backbone")
        if model.vision_backbone.get_num_patches() != PATCHES or model.vision_backbone.get_num_images_in_input() != 1:
            raise ValueError("FTM requires one 256-patch image")
        self.model = model
        self.module = module if module is not None else FeatureTokenModulation()
        if not isinstance(self.module, FeatureTokenModulation) or self.module.gamma.numel() != FUSED_WIDTH:
            raise ValueError("Expected a 2176-channel FeatureTokenModulation module")
        self._parameter_flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
        self._module_flags = [(part, part.training) for part in model.modules()]
        if freeze_base:
            model.requires_grad_(False)
            model.eval()
        self.module.to(device=next(model.parameters()).device)
        self.module.requires_grad_(True)
        model.add_module("ftm", self.module)
        try:
            self.handle = model.vision_backbone.register_forward_hook(self._replace)
        except BaseException:
            delattr(model, "ftm")
            for parameter, requires_grad in self._parameter_flags:
                parameter.requires_grad_(requires_grad)
            for part, training in self._module_flags:
                part.training = training
            raise

    def _replace(self, _vision, _inputs, output):
        if not isinstance(output, torch.Tensor) or output.shape[1:] != (PATCHES, FUSED_WIDTH):
            raise ValueError("Vision fusion output differs from [B,256,2176]")
        return self.module(output)

    def close(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
            delattr(self.model, "ftm")
            for parameter, requires_grad in self._parameter_flags:
                parameter.requires_grad_(requires_grad)
            for part, training in self._module_flags:
                part.training = training

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def trainable_parameters(model):
    parameters = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if {name for name, _ in parameters} != {"ftm.gamma", "ftm.beta"}:
        raise ValueError("Only FTM gamma and beta may be trainable")
    return [parameter for _, parameter in parameters]
