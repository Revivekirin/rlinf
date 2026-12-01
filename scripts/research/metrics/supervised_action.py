"""Masked supervised loss at the native parallel action-token positions."""

import torch
import torch.nn.functional as F

from scripts.research.data.action_labels import ACTION_DIM, BIN_COUNT, CHUNK_SIZE, VOCAB_SIZE


def action_logits(outputs, *, prompt_length, patches=256):
    logits = outputs.logits
    slots = CHUNK_SIZE * ACTION_DIM
    expected = patches + prompt_length + slots
    if logits.ndim != 3 or logits.shape[1] != expected or logits.shape[2] < VOCAB_SIZE:
        raise ValueError("LM logits differ from the pinned native sequence or vocabulary")
    start = patches + prompt_length - 1
    return logits[:, start:start + slots, VOCAB_SIZE - BIN_COUNT:VOCAB_SIZE]


def masked_action_cross_entropy(logits, token_ids, valid_positions):
    if logits.ndim != 3 or logits.shape[1:] != (CHUNK_SIZE * ACTION_DIM, BIN_COUNT):
        raise ValueError("Expected [B,56,256] native action logits")
    if token_ids.shape != logits.shape[:2] or valid_positions.shape != token_ids.shape:
        raise ValueError("Targets and validity mask must have shape [B,56]")
    if valid_positions.dtype != torch.bool or token_ids.dtype != torch.long:
        raise TypeError("Expected bool validity mask and int64 token IDs")
    if not torch.all((token_ids >= VOCAB_SIZE - BIN_COUNT) & (token_ids < VOCAB_SIZE)):
        raise ValueError("Action target ID is outside the native token range")
    if not bool(valid_positions.any()):
        raise ValueError("A supervised batch needs at least one valid action position")
    targets = token_ids - (VOCAB_SIZE - BIN_COUNT)
    per_position = F.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none")
    return per_position.masked_select(valid_positions).mean()
