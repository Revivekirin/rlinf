"""Read audited nominal RLDS episodes without inventing camera or timing evidence."""

import inspect
import io
import json
import hashlib
from pathlib import Path
import sys

from scripts.research.data.action_labels import ACTION_DIM, CHUNK_SIZE, chunk_labels, encode_action


SOURCE_REVISION = "a7c9ae18499b6eea8a32f78a9302327b752b1b5f"
SUITES = {"goal": "libero_goal_no_noops", "spatial": "libero_spatial_no_noops", "long": "libero_10_no_noops"}


def audit_and_split(expert_root, suite, timing_path, split_path):
    """Require source-bound timing evidence and a protocol-specific leakage gate."""
    expert_root = Path(expert_root).resolve()
    if suite not in SUITES:
        raise ValueError("Only audited Goal, Spatial, and LIBERO-10 sources are supported")
    audit = json.loads((expert_root / "outputs/dataset_analysis/trajectory_data" / f"{suite}.json").read_text())
    timing = json.loads(Path(timing_path).read_text())
    split = json.loads(Path(split_path).read_text())
    source = audit["source"]
    if (audit["status"] != "AUDITED" or audit["synthetic"]
            or source["revision"] != SOURCE_REVISION or audit["dataset_name"] != SUITES[suite]):
        raise ValueError("Expert archive differs from the pinned original RLDS source")
    if (timing.get("status") != "VERIFIED" or timing.get("alignment") != "pre_action"
            or timing.get("source_revision") != SOURCE_REVISION
            or timing.get("source_files_sha256") != source["source_files_sha256"]
            or timing.get("dataset_name") != SUITES[suite]
            or not timing.get("evidence")):
        raise ValueError("Source-bound pre-action image/action timing evidence is required")
    claims = set()
    for item in timing["evidence"]:
        if not isinstance(item, dict) or not item.get("explanation"):
            raise ValueError("Timing evidence needs a file hash, claim, and explanation")
        path = Path(item["path"])
        if not path.is_file() or file_sha256(path) != item.get("sha256"):
            raise ValueError(f"Timing evidence file changed or is missing: {path}")
        claims.add(item.get("claim"))
    if not {"producer_identity", "image_action_alignment", "state_action_alignment"} <= claims:
        raise ValueError("Timing evidence does not cover producer and action alignment")
    train_ids = split.get("train_episode_ids", [])
    heldout_ids = split.get("heldout_episode_ids", [])
    train = set(train_ids)
    heldout = set(heldout_ids)
    if (split.get("schema") not in (1, 2) or split.get("dataset_name") != SUITES[suite]
            or split.get("source_files_sha256") != source["source_files_sha256"]
            or not isinstance(train_ids, list) or not isinstance(heldout_ids, list)
            or not train or not heldout or train & heldout
            or len(train) != len(train_ids) or len(heldout) != len(heldout_ids)):
        raise ValueError("A disjoint, source-bound train/held-out split is required")
    rows = {row["episode_id"]: row for row in audit["episodes"]}
    if len(rows) != len(audit["episodes"]) or not train.union(heldout) <= rows.keys():
        raise ValueError("Split contains unknown or repeated expert episode IDs")
    train_tasks = {rows[episode_id]["task"] for episode_id in train}
    heldout_tasks = {rows[episode_id]["task"] for episode_id in heldout}
    if split["schema"] == 1:
        if train_tasks & heldout_tasks:
            raise ValueError("Original tasks overlap between train and held-out episodes")
    else:
        validate_protocol_split(split, rows, train, heldout, train_tasks, heldout_tasks)
    return audit, rows, train


def validate_protocol_split(split, rows, train, heldout, train_tasks, heldout_tasks):
    """Check episode, trajectory, state, task, and camera identities for schema 2."""
    protocol = split.get("protocol")
    if protocol not in {"seen_task_unseen_state", "seen_task_unseen_camera",
                        "unseen_task_unseen_camera"}:
        raise ValueError("Unknown adaptation/evaluation split protocol")
    if protocol.startswith("seen_task"):
        if not heldout_tasks <= train_tasks:
            raise ValueError("Seen-task evaluation requires every held-out task in training")
    elif train_tasks & heldout_tasks:
        raise ValueError("Original tasks overlap in strict unseen-task evaluation")

    groups = split.get("episode_groups")
    if not isinstance(groups, dict) or set(groups) != train | heldout:
        raise ValueError("Every split episode needs a provenance-bound identity group")
    identities = {}
    for partition, ids in (("train", train), ("heldout", heldout)):
        trajectories, states, cameras = set(), set(), set()
        for episode_id in ids:
            group = groups[episode_id]
            if not isinstance(group, dict):
                raise ValueError("Invalid episode identity group")
            trajectory = group.get("trajectory_id")
            physical = group.get("physical_state_ids")
            camera = group.get("camera_ids")
            if (not isinstance(trajectory, str) or not trajectory
                    or not isinstance(physical, list) or not physical
                    or not isinstance(camera, list) or not camera
                    or any(not isinstance(value, str) or not value for value in physical + camera)
                    or len(physical) != rows[episode_id].get("steps")
                    or len(set(physical)) != len(physical) or len(set(camera)) != len(camera)):
                raise ValueError("Trajectory, physical-state, and camera IDs are required")
            trajectories.add(trajectory)
            states.update(physical)
            cameras.update(camera)
        identities[partition] = (trajectories, states, cameras)
    train_trajectory, train_state, train_camera = identities["train"]
    heldout_trajectory, heldout_state, heldout_camera = identities["heldout"]
    if train_trajectory & heldout_trajectory or train_state & heldout_state:
        raise ValueError("Trajectory or physical state leaks across partitions")
    if protocol.endswith("unseen_camera") and train_camera & heldout_camera:
        raise ValueError("Unseen-camera evaluation shares a camera ID with training")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_source_inventory(expert_root, suite, audit):
    """Check every source shard against the existing audited file inventory."""
    source_path = Path(expert_root) / "data/data/modified_libero_rlds" / SUITES[suite] / "1.0.0"
    for name, expected in audit["source"]["files"].items():
        path = source_path / name
        if not path.is_file() or path.stat().st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]:
            raise ValueError(f"Original RLDS source file differs from the audit: {path}")
    return source_path


def iter_nominal_samples(expert_root, suite, stats, timing_path, split_path):
    """Yield source-hash-checked expert image/action chunks for nominal validation."""
    import numpy as np
    from PIL import Image
    import tensorflow as tf
    import tensorflow_datasets as tfds

    audit, rows, selected = audit_and_split(expert_root, suite, timing_path, split_path)
    expert_root = Path(expert_root).resolve()
    source_path = expert_root / "data/data/modified_libero_rlds" / SUITES[suite] / "1.0.0"
    if not source_path.is_dir():
        raise FileNotFoundError(f"Original RLDS source unavailable: {source_path}")
    if str(expert_root) not in sys.path:
        sys.path.insert(0, str(expert_root))
    from experiments.dataset_analysis.audit import record
    from experiments.fewshot_sft.prepare_dataset import episodes

    if not Path(inspect.getfile(record)).resolve().is_relative_to(expert_root):
        raise ValueError("Expert auditor imported from a different checkout")
    tf.config.set_visible_devices([], "GPU")
    builder = tfds.builder_from_directory(str(source_path))
    seen = set()
    for episode_id, episode in episodes(builder):
        if episode_id not in selected:
            continue
        measured = record(episode, episode_id, suite, "train")
        archived = rows[episode_id]
        if measured["sha256"] != archived["sha256"] or measured["steps"] != archived["steps"]:
            raise ValueError(f"Original RLDS payload differs from the audited episode: {episode_id}")
        steps = episode["steps"]
        actions = [np.asarray(step["action"], dtype=np.float32) for step in steps]
        if any(action.shape != (ACTION_DIM,) for action in actions):
            raise ValueError("Expert actions must have seven dimensions")
        for index, step in enumerate(steps):
            chunk, valid = chunk_labels(actions, index)
            tokens = [token for action in chunk for token in encode_action(action, stats)]
            with Image.open(io.BytesIO(step["observation"]["image"])) as image:
                rgb = np.asarray(image.convert("RGB")).copy()
            if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
                raise ValueError("Expected nominal policy RGB [256,256,3] uint8")
            language = step["language_instruction"]
            language = language.decode() if isinstance(language, bytes) else str(language)
            yield {
                "rgb": rgb, "state": np.asarray(step["observation"]["state"], dtype=np.float32),
                "language": language, "token_ids": tokens, "valid_positions": valid,
                "episode_id": episode_id, "timestep": index, "original_task": archived["task"],
                "source_file_path": archived["source_file_path"], "camera": "nominal",
            }
        seen.add(episode_id)
    if seen != selected:
        raise ValueError(f"Missing selected source episodes: {sorted(selected - seen)}")
