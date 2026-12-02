"""Bounded real-GRPO FLA integration probe on synthetic input only."""

import torch

from scripts.common.integrity import sha
from scripts.research.core.artifacts import write_json
from scripts.research.metrics.supervised_action import action_logits, masked_action_cross_entropy
from scripts.research.models.fla import AttachedFLA, trainable_parameters
from scripts.research.models.ftm_checkpoint import load_fla_adapter, save_fla_adapter
from scripts.research.models.ftm_integration import (CHECKS, _observation, _same_prediction,
                                                    _same_state_dict, _training_targets)
from scripts.research.models.supervised_oft import native_inputs


PARAMETERS = 4_713_984


def probe_fla(policy, checkpoint, stats, targets, out):
    """Verify scoped SigLIP MLP-only FLA without an optimizer update."""
    model = policy.model
    if not torch.cuda.is_available() or next(model.parameters()).device.type != "cuda":
        raise RuntimeError("Real-model FLA integration requires CUDA")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    observation = _observation()
    base_parameters = tuple(model.parameters())
    flags = tuple(parameter.requires_grad for parameter in base_parameters)
    modes = tuple(module.training for module in model.modules())
    buffers = tuple(model.buffers())
    buffer_versions = tuple(value._version for value in buffers)
    target_modules = {name: dict(model.named_modules())[name] for name in targets}
    hooks = {name: tuple(layer._forward_hooks) for name, layer in target_modules.items()}
    base = policy.predict(observation)
    versions = tuple(parameter._version for parameter in base_parameters)
    records = {}

    def checked(name, condition, **details):
        if not bool(condition):
            raise AssertionError(f"FLA integration check failed: {name}: {details}")
        records[name] = {"passed": True, **details}
        write_json(out / f"progress-{len(records):02d}-{name}.json", records[name])

    tokens = base[1]["forward_inputs"]["action_tokens"]
    checked("native_decoding", base[0].shape == (1, 8, 7)
            and tokens.shape == (1, 8, 7)
            and bool(torch.isfinite(base[0]).all())
            and bool(((tokens >= 31744) & (tokens < 32000)).all()),
            action_shape=list(base[0].shape), token_shape=list(tokens.shape))
    with AttachedFLA(model, rank=16, targets=targets) as attached:
        zero_prediction = policy.predict(observation)
        checked("zero_identity", _same_prediction(base, zero_prediction),
                comparison="bitwise native decoded actions and tokens")
        parameters = trainable_parameters(model)
        checked("base_unchanged", sum(p.numel() for p in parameters) == PARAMETERS
                and all(not p.requires_grad for p in base_parameters),
                trainable_parameters=sum(p.numel() for p in parameters),
                target_linears=len(targets))
        inputs = native_inputs(model, observation["main_images"], observation["states"],
                               observation["task_descriptions"])
        outputs = model.default_forward(**inputs, output_hidden_states=False,
                                        compute_logprobs=False, compute_values=False)
        logits = action_logits(outputs, prompt_length=inputs["input_ids"].shape[1])
        target = _training_targets(tokens, logits.device)
        valid = torch.zeros_like(target, dtype=torch.bool)
        valid[:, :7] = True
        loss = masked_action_cross_entropy(logits, target, valid)
        changed = target.clone()
        changed[:, 7:] = 31744
        masked_same = torch.equal(loss.detach(),
                                  masked_action_cross_entropy(logits, changed, valid).detach())
        checked("action_logits", logits.shape == (1, 56, 256)
                and bool(torch.isfinite(loss)) and masked_same,
                shape=list(logits.shape), masked_loss=float(loss.detach().cpu()),
                padded_targets_ignored=masked_same)
        loss.backward()
        gradients = [p.grad for p in parameters]
        b_gradients = [update.B.grad for update in attached.module.updates.values()]
        missing_gradients = sum(grad is None for grad in gradients)
        nonzero_b_targets = sum(grad is not None and bool((grad != 0).any())
                                for grad in b_gradients)
        checked("adapter_gradients", all(grad is not None and bool(torch.isfinite(grad).all())
                                         for grad in gradients)
                and nonzero_b_targets > 0
                and all(p.grad is None for p in base_parameters),
                missing_gradients=missing_gradients,
                nonzero_B_targets=nonzero_b_targets)
        del outputs, logits, loss, inputs, target, changed, valid
        contract = out / "synthetic-input.json"
        write_json(contract, {"status": "SYNTHETIC_ONLY", "rgb": "zero uint8 [1,256,256,3]",
                              "state": "zero [1,8]", "updates": 0})
        directory = out / "adapter"
        metadata = save_fla_adapter(directory, attached.module, checkpoint=checkpoint,
                                    dataset={"protocol": "integration_probe",
                                             "manifest_sha256": sha(contract)},
                                    stats=stats, training={"updates": 0, "purpose": "FLA integration only"})
        reloaded, loaded_metadata = load_fla_adapter(directory, model, expected_checkpoint=checkpoint)
        checked("checkpoint_round_trip", metadata == loaded_metadata
                and _same_state_dict(attached.module.state_dict(), reloaded.state_dict()),
                adapter_sha256=metadata["adapter_sha256"], metadata_sha256=sha(directory / "metadata.json"))
    checked("attachment_cleanup", not hasattr(model, "fla")
            and all(tuple(layer._forward_hooks) == hooks[name] for name, layer in target_modules.items())
            and _same_prediction(base, policy.predict(observation)),
            checked_targets=len(targets))
    with AttachedFLA(model, module=reloaded, targets=targets) as _attached:
        checked("reload_equality", _same_prediction(zero_prediction, policy.predict(observation)),
                comparison="bitwise native decoded actions and tokens")
    checked("buffers_and_modes", tuple(module.training for module in model.modules()) == modes
            and tuple(value._version for value in buffers) == buffer_versions
            and tuple(p.requires_grad for p in base_parameters) == flags,
            buffer_count=len(buffers), module_count=len(modes))
    checked("base_unchanged", tuple(p._version for p in base_parameters) == versions
            and all(p.grad is None for p in base_parameters),
            parameter_count=len(base_parameters), check="version counters unchanged; zero optimizer steps")
    device = torch.cuda.current_device()
    memory = {"device_name": torch.cuda.get_device_name(device),
              "total_bytes": torch.cuda.get_device_properties(device).total_memory,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    checked("memory_recorded", 0 < memory["peak_allocated_bytes"] <= memory["total_bytes"], **memory)
    evidence = {}
    for name in CHECKS:
        path = out / f"{name}.json"
        write_json(path, records[name])
        evidence[name] = {"path": str(path.resolve()), "sha256": sha(path),
                          "explanation": "Measured on pinned GRPO with synthetic RGB; no optimizer update"}
    gate = {"schema": 1, "status": "VERIFIED", "scope": "FLA real-model engineering only",
            "repo_id": checkpoint["repo_id"], "revision": checkpoint["revision"],
            "adapter": "fla", "config_sha256": checkpoint["config_sha256"],
            "dataset_statistics_sha256": checkpoint["dataset_statistics_sha256"],
            "checks": {name: True for name in CHECKS}, "evidence": evidence}
    write_json(out / "integration.json", gate)
    return gate
