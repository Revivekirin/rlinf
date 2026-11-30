"""CPU contract for LIBERO simulator actions and native OpenVLA-OFT token IDs."""

from bisect import bisect_right


ACTION_DIM = 7
CHUNK_SIZE = 8
VOCAB_SIZE = 32000
BIN_COUNT = 256
BIN_EDGES = tuple(-1.0 + 2.0 * i / (BIN_COUNT - 1) for i in range(BIN_COUNT))
BIN_CENTERS = tuple((BIN_EDGES[i] + BIN_EDGES[i + 1]) / 2 for i in range(BIN_COUNT - 1))


def simulator_to_policy_action(action):
    """Apply the native LIBERO RLDS gripper transform to one raw simulator action."""
    if len(action) != ACTION_DIM:
        raise ValueError("Expected a seven-dimensional LIBERO action")
    return tuple(action[:6]) + (1.0 - min(1.0, max(0.0, action[6])),)


def encode_action(action, stats):
    """Encode one raw simulator action using checkpoint q01/q99/mask statistics."""
    policy = simulator_to_policy_action(action)
    low, high, mask = (stats[key] for key in ("q01", "q99", "mask"))
    if any(len(values) != ACTION_DIM for values in (low, high, mask)):
        raise ValueError("Expected seven action statistics per field")
    normalized = tuple(
        min(1.0, max(-1.0, 2.0 * (value - lo) / (hi - lo + 1e-8) - 1.0))
        if active else value
        for value, lo, hi, active in zip(policy, low, high, mask)
    )
    return tuple(VOCAB_SIZE - bisect_right(BIN_EDGES, value) for value in normalized)


def decode_tokens(token_ids, stats):
    """Decode native token IDs to policy-space continuous actions."""
    if len(token_ids) != ACTION_DIM or any(
        not VOCAB_SIZE - BIN_COUNT <= token < VOCAB_SIZE for token in token_ids
    ):
        raise ValueError("Expected seven native action token IDs")
    low, high, mask = (stats[key] for key in ("q01", "q99", "mask"))
    centers = (BIN_CENTERS[min(max(VOCAB_SIZE - token - 1, 0), BIN_COUNT - 2)] for token in token_ids)
    return tuple(
        0.5 * (value + 1.0) * (hi - lo + 1e-8) + lo if active else value
        for value, lo, hi, active in zip(centers, low, high, mask)
    )


def chunk_labels(actions, start):
    """Return eight time-major actions and a per-position validity mask."""
    if not 0 <= start < len(actions):
        raise ValueError("Chunk start must name an action in the episode")
    if any(len(action) != ACTION_DIM for action in actions):
        raise ValueError("Expected seven-dimensional actions")
    chunk = tuple(actions[min(start + i, len(actions) - 1)] for i in range(CHUNK_SIZE))
    valid = tuple(start + i < len(actions) for i in range(CHUNK_SIZE))
    return chunk, tuple(flag for flag in valid for _ in range(ACTION_DIM))
