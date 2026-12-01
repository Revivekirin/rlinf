"""Differentiable supervised forward through the native parallel OFT placeholders."""

import torch

from scripts.research.metrics.supervised_action import action_logits, masked_action_cross_entropy


def native_inputs(model, rgb, states, language):
    """Use the policy's own image processor, tokenizer, and inference prompt."""
    if rgb.ndim != 4 or rgb.shape[1:] != (256, 256, 3) or rgb.dtype != torch.uint8:
        raise ValueError("Expected RGB [B,256,256,3] uint8")
    if states.shape != (rgb.shape[0], 8) or len(language) != rgb.shape[0]:
        raise ValueError("Expected one 8D state and instruction per image")
    if model.vision_backbone.get_num_images_in_input() != 1:
        raise ValueError("This supervised path expects one main image")
    prompts = [f"In: What action should the robot take to {text.lower()}?\nOut: " for text in language]
    images = rgb.permute(0, 3, 1, 2).unsqueeze(1)
    processed = model.input_processor(
        text=prompts, images={"images": images}, proprio_states=states,
        padding="max_length", max_length=model.max_prompt_length,
    )
    parameter = next(model.parameters())
    pixel_values = processed["pixel_values"].to(device=parameter.device, dtype=parameter.dtype)
    batch, count, channels, height, width = pixel_values.shape
    return {
        "input_ids": processed["input_ids"].to(device=parameter.device, dtype=torch.long),
        "attention_mask": processed["attention_mask"].to(device=parameter.device, dtype=torch.bool),
        "pixel_values": pixel_values.reshape(batch, count * channels, height, width),
    }


def supervised_forward(model, inputs, token_ids, valid_positions):
    """Compute masked CE; no expert action prefixes enter the model inputs."""
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise RuntimeError("Supervised OFT forward requires autograd, not inference mode")
    outputs = model.default_forward(**inputs, output_hidden_states=False,
                                    compute_logprobs=False, compute_values=False)
    patches = model.vision_backbone.get_num_patches() * model.vision_backbone.get_num_images_in_input()
    logits = action_logits(outputs, prompt_length=inputs["input_ids"].shape[1], patches=patches)
    return masked_action_cross_entropy(logits, token_ids, valid_positions)
