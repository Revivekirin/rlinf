"""One bounded real-checkpoint FTM contract probe; no policy updates."""

from pathlib import Path

import torch

from scripts.common.integrity import sha
from scripts.research.core.artifacts import write_json
from scripts.research.metrics.supervised_action import action_logits, masked_action_cross_entropy
from scripts.research.models.ftm import AttachedFTM, trainable_parameters
from scripts.research.models.ftm_checkpoint import load_adapter, save_adapter
from scripts.research.models.supervised_oft import native_inputs


CHECKS = ("zero_identity", "attachment_cleanup", "base_unchanged", "adapter_gradients",
          "action_logits", "native_decoding", "checkpoint_round_trip", "reload_equality",
          "buffers_and_modes", "memory_recorded")


def _observation():
    """Use the native 256-square environment RGB before model preprocessing."""
    return {"main_images": torch.zeros(1, 256, 256, 3, dtype=torch.uint8),
            "states": torch.zeros(1, 8),
            "task_descriptions": ["pick up the object"]}


def _same_prediction(left, right):
    return (torch.equal(left[0], right[0])
            and torch.equal(left[1]["forward_inputs"]["action_tokens"],
                            right[1]["forward_inputs"]["action_tokens"]))


def _training_targets(inference_tokens, device):
    """Leave inference mode before using decoded tokens in differentiable CE."""
    return inference_tokens.reshape(1, 56).to(device=device, dtype=torch.long).clone()


def _same_state_dict(left, right):
    """Compare saved CPU weights with a live adapter on any device."""
    return set(left) == set(right) and all(
        torch.equal(left[name].detach().cpu(), right[name].detach().cpu())
        for name in left
    )


def probe_ftm(policy, checkpoint, stats, out):
    """Measure all Gate B contracts on one synthetic input, without an optimizer step."""
    model = policy.model
    if not torch.cuda.is_available() or next(model.parameters()).device.type != "cuda":
        raise RuntimeError("Real-model integration requires one CUDA policy")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    observation = _observation()
    base_parameters = tuple(model.parameters())
    parameter_flags = tuple(p.requires_grad for p in base_parameters)
    base_buffers = tuple(model.buffers())
    module_modes = tuple(part.training for part in model.modules())
    hook_ids = tuple(model.vision_backbone._forward_hooks)
    records = {}
    progress_count = 0

    def checked(name, condition, **details):
        nonlocal progress_count
        if not bool(condition):
            raise AssertionError(f"Gate B check failed: {name}: {details}")
        records[name] = {**records.get(name, {}), "passed": True, **details}
        write_json(out / f"progress-{progress_count:02d}-{name}.json", records[name])
        progress_count += 1

    features = {}
    handle = model.vision_backbone.register_forward_hook(
        lambda _module, _inputs, output: features.update(base=output.detach().cpu().clone()))
    try:
        base = policy.predict(observation)
    finally:
        handle.remove()
    parameter_versions = tuple(p._version for p in base_parameters)
    buffer_versions = tuple(b._version for b in base_buffers)
    actions, result = base
    tokens = result["forward_inputs"]["action_tokens"]
    checked("native_decoding", actions.shape == (1, 8, 7)
            and tokens.shape == (1, 8, 7)
            and bool(torch.isfinite(actions).all())
            and bool(((tokens >= 31744) & (tokens < 32000)).all()),
            action_shape=list(actions.shape), token_shape=list(tokens.shape))

    with AttachedFTM(model) as attached:
        handle = model.vision_backbone.register_forward_hook(
            lambda _module, _inputs, output: features.update(adapted=output.detach().cpu().clone()))
        try:
            zero_prediction = policy.predict(observation)
        finally:
            handle.remove()
        checked("zero_identity", torch.equal(features["base"], features["adapted"])
                and _same_prediction(base, zero_prediction),
                comparison="bitwise fused features, native decoded actions and tokens",
                fused_shape=list(features["base"].shape))
        parameters = trainable_parameters(model)
        checked("base_unchanged", len(parameters) == 2
                and {id(p) for p in parameters} == {id(attached.module.gamma), id(attached.module.beta)}
                and all(not p.requires_grad for p in base_parameters),
                trainable_names=[name for name, p in model.named_parameters() if p.requires_grad])
        inputs = native_inputs(model, observation["main_images"],
                               observation["states"], observation["task_descriptions"])
        outputs = model.default_forward(**inputs, output_hidden_states=False,
                                        compute_logprobs=False, compute_values=False)
        logits = action_logits(outputs, prompt_length=inputs["input_ids"].shape[1])
        target = _training_targets(tokens, logits.device)
        valid = torch.zeros_like(target, dtype=torch.bool)
        valid[:, :7] = True
        loss = masked_action_cross_entropy(logits, target, valid)
        padded_changed = target.clone()
        padded_changed[:, 7:] = 31744
        masked_same = torch.equal(loss.detach(),
                                  masked_action_cross_entropy(logits, padded_changed, valid).detach())
        checked("action_logits", logits.shape == (1, 56, 256)
                and bool(torch.isfinite(loss)) and masked_same,
                shape=list(logits.shape), masked_loss=float(loss.detach().cpu()),
                valid_positions=7, padded_targets_ignored=masked_same)
        loss.backward()
        checked("adapter_gradients", all(p.grad is not None
                and bool(torch.isfinite(p.grad).all())
                and bool((p.grad != 0).any()) for p in parameters)
                and all(p.grad is None for p in base_parameters),
                gamma_grad_norm=float(attached.module.gamma.grad.float().norm().detach().cpu()),
                beta_grad_norm=float(attached.module.beta.grad.float().norm().detach().cpu()))
        del outputs, logits, loss, inputs, target, padded_changed, valid
        directory = out / "adapter"
        metadata = save_adapter(directory, attached.module, checkpoint=checkpoint,
                                dataset={"protocol": "integration_probe", "input": "synthetic_zero_rgb"},
                                stats=stats, training={"updates": 0, "purpose": "Gate B only"})
        reloaded, loaded_metadata = load_adapter(directory, expected_checkpoint=checkpoint)
        checked("checkpoint_round_trip", metadata == loaded_metadata
                and _same_state_dict(attached.module.state_dict(), reloaded.state_dict()),
                adapter_sha256=metadata["adapter_sha256"],
                metadata_sha256=sha(directory / "metadata.json"))
    checked("attachment_cleanup", not hasattr(model, "ftm")
            and tuple(model.vision_backbone._forward_hooks) == hook_ids
            and _same_prediction(base, policy.predict(observation)),
            hook_count_before=len(hook_ids),
            hook_count_after=len(model.vision_backbone._forward_hooks))
    with AttachedFTM(model, module=reloaded) as _attached:
        checked("reload_equality", _same_prediction(zero_prediction, policy.predict(observation)),
                comparison="bitwise native decoded actions and tokens")
    checked("buffers_and_modes", tuple(part.training for part in model.modules()) == module_modes
            and tuple(b._version for b in base_buffers) == buffer_versions
            and tuple(p.requires_grad for p in base_parameters) == parameter_flags,
            buffer_count=len(base_buffers), module_count=len(module_modes))
    checked("base_unchanged", tuple(p._version for p in base_parameters) == parameter_versions
            and all(p.grad is None for p in base_parameters),
            parameter_count=len(base_parameters),
            check="parameter version counters unchanged; no optimizer step")
    device = torch.cuda.current_device()
    memory = {"device_name": torch.cuda.get_device_name(device),
              "total_bytes": torch.cuda.get_device_properties(device).total_memory,
              "allocated_bytes": torch.cuda.memory_allocated(device),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    checked("memory_recorded", memory["peak_allocated_bytes"] > 0
            and memory["peak_allocated_bytes"] <= memory["total_bytes"], **memory)

    evidence = {}
    for name in CHECKS:
        path = out / f"{name}.json"
        write_json(path, records[name])
        evidence[name] = {"path": str(path.resolve()), "sha256": sha(path),
                          "explanation": "Measured on the pinned GRPO policy with one synthetic RGB input"}
    gate = {"schema": 1, "status": "VERIFIED", "repo_id": checkpoint["repo_id"],
            "revision": checkpoint["revision"], "adapter": "ftm",
            "config_sha256": checkpoint["config_sha256"],
            "dataset_statistics_sha256": checkpoint["dataset_statistics_sha256"],
            "checks": {name: True for name in CHECKS}, "evidence": evidence}
    write_json(out / "integration.json", gate)
    return gate
