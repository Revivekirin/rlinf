"""Read audited nominal RLDS episodes without inventing camera or timing evidence."""

import inspect
import io
import json
import hashlib
from pathlib import Path
import sys
from collections import defaultdict, deque
import random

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


def balanced_source_order(episodes, count, seed):
    """Freeze a reproducible round robin over tasks and episodes, without replacement."""
    if not isinstance(count, int) or count <= 0 or not isinstance(seed, int):
        raise ValueError("Positive sample count and integer seed required")
    groups = defaultdict(list)
    seen = set()
    for row in episodes:
        suite, task, episode_id, length = (row[key] for key in ("suite", "task", "episode_id", "steps"))
        if suite not in SUITES or not task or not episode_id or not isinstance(length, int) or length <= 0:
            raise ValueError("Invalid audited source episode")
        identity = (suite, episode_id)
        if identity in seen:
            raise ValueError("Repeated source episode")
        seen.add(identity)
        groups[(suite, task)].append(row)
    if not groups or sum(row["steps"] for row in episodes) < count:
        raise ValueError("Not enough unique audited source steps")
    rng = random.Random(seed)
    task_queue = deque()
    episode_queues = {}
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda row: row["episode_id"])
        rng.shuffle(rows)
        episode_queues[key] = deque((row, deque(rng.sample(range(row["steps"]), row["steps"])))
                                    for row in rows)
        task_queue.append(key)
    order = []
    while len(order) < count:
        key = task_queue.popleft()
        row, positions = episode_queues[key].popleft()
        order.append({"suite": row["suite"], "episode_id": row["episode_id"],
                      "timestep": positions.popleft()})
        if positions:
            episode_queues[key].append((row, positions))
        if episode_queues[key]:
            task_queue.append(key)
    return order


def source_training_manifest(expert_root, contracts, *, count, seed):
    """Build only from three independently passing historical RLDS timing gates."""
    if set(contracts) != set(SUITES):
        raise ValueError("Goal, Spatial and LIBERO-10 contracts are all required")
    source, episodes = {}, []
    for suite in SUITES:
        timing, split = map(Path, contracts[suite])
        audit, rows, selected = audit_and_split(expert_root, suite, timing, split)
        verify_source_inventory(expert_root, suite, audit)
        source[suite] = {"dataset_name": SUITES[suite],
                         "source_files_sha256": audit["source"]["source_files_sha256"],
                         "audit_sha256": file_sha256(Path(expert_root) / "outputs/dataset_analysis/trajectory_data" / f"{suite}.json"),
                         "timing_path": str(timing.resolve()), "timing_sha256": file_sha256(timing),
                         "split_path": str(split.resolve()), "split_sha256": file_sha256(split)}
        episodes.extend({"suite": suite, "episode_id": episode_id,
                         "task": rows[episode_id]["task"], "steps": rows[episode_id]["steps"],
                         "sha256": rows[episode_id]["sha256"]} for episode_id in sorted(selected))
    order = balanced_source_order(episodes, count, seed)
    return {"schema": 1, "status": "VERIFIED", "protocol": "source_only",
            "source_revision": SOURCE_REVISION, "expert_root": str(Path(expert_root).resolve()),
            "seed": seed, "episodes": episodes, "sources": source, "sample_order": order,
            "sample_order_sha256": hashlib.sha256(json.dumps(order, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}


def provisional_baseline_manifest(expert_root, evidence, *, stats_sha256, count, seed):
    """Freeze audited nominal bytes for research without asserting historical timing."""
    if not isinstance(stats_sha256, str) or len(stats_sha256) != 64:
        raise ValueError("Checkpoint action-statistics hash is required")
    if set(evidence) != {"reference_source_code", "nine_episode_lag_diagnostic"}:
        raise ValueError("Reference code and nine-episode lag diagnostic are required")
    bound_evidence = {}
    for claim, path in evidence.items():
        path = Path(path).resolve()
        if not path.is_file():
            raise ValueError(f"Missing supporting evidence: {path}")
        bound_evidence[claim] = {"path": str(path), "sha256": file_sha256(path)}
    source, episodes = {}, []
    expert_root = Path(expert_root).resolve()
    for suite in SUITES:
        audit_path = expert_root / "outputs/dataset_analysis/trajectory_data" / f"{suite}.json"
        audit = json.loads(audit_path.read_text())
        identity = audit.get("source", {})
        rows = audit.get("episodes")
        if (audit.get("status") != "AUDITED" or audit.get("synthetic") is not False
                or audit.get("dataset_name") != SUITES[suite]
                or identity.get("revision") != SOURCE_REVISION
                or not isinstance(identity.get("files"), dict) or not identity["files"]
                or not isinstance(rows, list) or not rows):
            raise ValueError(f"Missing audited schema or pinned source identity: {suite}")
        verify_source_inventory(expert_root, suite, audit)
        source_path = expert_root / "data/data/modified_libero_rlds" / SUITES[suite] / "1.0.0"
        # Match the original auditor's recursive, relative-path inventory. TFDS
        # shards can live below split directories rather than at version root.
        actual_files = {str(path.relative_to(source_path)) for path in source_path.rglob("*")
                        if path.is_file() and ".git" not in path.parts and ".cache" not in path.parts
                        and not path.name.startswith("dataset_statistics_")}
        if actual_files != set(identity["files"]):
            raise ValueError(f"Provisional source inventory differs: {suite}; "
                             f"extra={sorted(actual_files - set(identity['files']))}, "
                             f"missing={sorted(set(identity['files']) - actual_files)}")
        if len({row.get("episode_id") for row in rows}) != len(rows):
            raise ValueError("Duplicate audited episode IDs")
        for row in rows:
            if (not all(row.get(key) for key in ("episode_id", "task", "sha256", "source_file_path"))
                    or not isinstance(row.get("steps"), int) or row["steps"] <= 0
                    or len(row["sha256"]) != 64):
                raise ValueError("Missing audited episode hash or schema")
            episodes.append({"suite": suite, "episode_id": row["episode_id"],
                             "task": row["task"], "steps": row["steps"], "sha256": row["sha256"],
                             "source_file_path": row["source_file_path"]})
        source[suite] = {"dataset_name": SUITES[suite],
                         "source_files_sha256": identity["source_files_sha256"],
                         "audit_sha256": file_sha256(audit_path)}
    order = balanced_source_order(episodes, count, seed)
    return {"schema": 1, "status": "PROVISIONAL", "protocol": "provisional_baseline",
            "timing_status": "INFERRED", "timing_alignment": "pre_action_inferred",
            "promotion": "forbidden_without_new_evidence", "source_revision": SOURCE_REVISION,
            "expert_root": str(expert_root), "action_stats_sha256": stats_sha256,
            "evidence": bound_evidence, "seed": seed, "episodes": episodes, "sources": source,
            "sample_order": order,
            "sample_order_sha256": hashlib.sha256(json.dumps(order, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}


def verify_provisional_baseline_manifest(path, stats):
    manifest = json.loads(Path(path).read_text())
    if (not isinstance(stats, dict) or any(key not in stats or len(stats[key]) != 7
                                           for key in ("q01", "q99", "mask"))
            or stats["mask"] != [True] * 6 + [False]):
        raise ValueError("Invalid native checkpoint action statistics")
    if (manifest.get("schema") != 1 or manifest.get("status") != "PROVISIONAL"
            or manifest.get("protocol") != "provisional_baseline"
            or manifest.get("timing_status") != "INFERRED"
            or manifest.get("promotion") != "forbidden_without_new_evidence"
            or manifest.get("source_revision") != SOURCE_REVISION
            or not isinstance(manifest.get("sample_order"), list) or not manifest["sample_order"]
            or manifest.get("action_stats_sha256") != sha_stats(stats)):
        raise ValueError("Invalid provisional manifest or checkpoint action statistics")
    evidence = {key: value["path"] for key, value in manifest["evidence"].items()}
    rebuilt = provisional_baseline_manifest(manifest["expert_root"], evidence,
                                            stats_sha256=sha_stats(stats),
                                            count=len(manifest["sample_order"]), seed=manifest["seed"])
    if rebuilt != manifest:
        raise ValueError("Provisional manifest differs from hashed source evidence")
    return manifest


def verify_source_training_manifest(path):
    """Rebuild from live evidence and reject changed contracts, episodes or sample order."""
    manifest = json.loads(Path(path).read_text())
    if (manifest.get("schema") != 1 or manifest.get("status") != "VERIFIED"
            or manifest.get("protocol") != "source_only" or manifest.get("source_revision") != SOURCE_REVISION
            or not isinstance(manifest.get("sources"), dict) or set(manifest["sources"]) != set(SUITES)
            or not isinstance(manifest.get("sample_order"), list) or not manifest["sample_order"]):
        raise ValueError("Incomplete source training manifest")
    contracts = {suite: (row["timing_path"], row["split_path"])
                 for suite, row in manifest["sources"].items()}
    rebuilt = source_training_manifest(manifest["expert_root"], contracts,
                                       count=len(manifest["sample_order"]), seed=manifest["seed"])
    if rebuilt != manifest:
        raise ValueError("Source training manifest differs from audited evidence")
    return manifest


def iter_balanced_nominal_samples(manifest, stats):
    """Read the existing audited RLDS loader and yield the sealed cross-suite order."""
    manifest = verify_source_training_manifest(manifest)
    wanted = defaultdict(lambda: defaultdict(set))
    for item in manifest["sample_order"]:
        wanted[item["suite"]][item["episode_id"]].add(item["timestep"])
    found = {}
    for suite, source in manifest["sources"].items():
        for sample in iter_nominal_samples(manifest["expert_root"], suite, stats,
                                           source["timing_path"], source["split_path"],
                                           positions=wanted[suite]):
            key = (suite, sample["episode_id"], sample["timestep"])
            found[key] = sample
    if len(found) != len(manifest["sample_order"]):
        raise ValueError("Frozen source sample order contains missing or duplicate steps")
    for item in manifest["sample_order"]:
        yield found[item["suite"], item["episode_id"], item["timestep"]]


def iter_provisional_baseline_samples(path, stats, *, limit=None):
    """Use the native RLDS reader with a separately authenticated provisional gate."""
    manifest = verify_provisional_baseline_manifest(path, stats)
    if limit is not None and (not isinstance(limit, int) or limit <= 0):
        raise ValueError("Positive provisional sample limit required")
    order = manifest["sample_order"][:limit]
    wanted = defaultdict(lambda: defaultdict(set))
    for item in order:
        wanted[item["suite"]][item["episode_id"]].add(item["timestep"])
    found = {}
    for suite in SUITES:
        if not wanted[suite]:
            continue
        rows = {row["episode_id"]: row for row in manifest["episodes"]
                if row["suite"] == suite and row["episode_id"] in wanted[suite]}
        for sample in iter_nominal_samples(manifest["expert_root"], suite, stats, None, None,
                                           positions=wanted[suite], provisional_rows=rows):
            found[suite, sample["episode_id"], sample["timestep"]] = sample
    if len(found) != len(order):
        raise ValueError("Provisional sample order has missing or duplicate steps")
    for item in order:
        yield found[item["suite"], item["episode_id"], item["timestep"]]


def iter_nominal_samples(expert_root, suite, stats, timing_path, split_path, *, positions=None,
                         provisional_rows=None):
    """Yield source-hash-checked expert image/action chunks for nominal validation."""
    import numpy as np
    from PIL import Image
    import tensorflow as tf
    import tensorflow_datasets as tfds

    if provisional_rows is None:
        audit, rows, selected = audit_and_split(expert_root, suite, timing_path, split_path)
    else:
        rows, selected = provisional_rows, set(provisional_rows)
        if not rows or not all(row.get("sha256") and row.get("steps") for row in rows.values()):
            raise ValueError("Missing provisional episode hashes")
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
        if provisional_rows is not None and any(
                not np.isfinite(action).all() or not -1 <= float(action[6]) <= 1
                for action in actions):
            raise ValueError("Invalid provisional native action labels")
        for index, step in enumerate(steps):
            if positions is not None and index not in positions.get(episode_id, ()):
                continue
            chunk, valid = chunk_labels(actions, index)
            tokens = [token for action in chunk for token in encode_action(action, stats)]
            if provisional_rows is not None and any(not 31744 <= token < 32000 for token in tokens):
                raise ValueError("Invalid provisional action tokens")
            with Image.open(io.BytesIO(step["observation"]["image"])) as image:
                rgb = np.asarray(image.convert("RGB")).copy()
            if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
                raise ValueError("Expected nominal policy RGB [256,256,3] uint8")
            language = step["language_instruction"]
            language = language.decode() if isinstance(language, bytes) else str(language)
            state = np.asarray(step["observation"]["state"], dtype=np.float32)
            if provisional_rows is not None and (state.shape != (8,) or not np.isfinite(state).all()
                                                  or not language.strip()):
                raise ValueError("Invalid provisional observation schema")
            yield {
                "rgb": rgb, "state": state,
                "language": language, "token_ids": tokens, "valid_positions": valid,
                "suite": suite, "episode_id": episode_id, "timestep": index, "original_task": archived["task"],
                "source_file_path": archived["source_file_path"], "camera": "nominal",
            }
        seen.add(episode_id)
        if provisional_rows is not None and seen == selected:
            break
    if seen != selected:
        raise ValueError(f"Missing selected source episodes: {sorted(selected - seen)}")


def audit_one_shot_manifest(path, *, stats_sha256):
    """Reject unverifiable one-shot camera supervision and split leakage."""
    import numpy as np

    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    if (manifest.get("schema") != 1 or manifest.get("protocol") != "one_shot_camera"
            or manifest.get("status") != "VERIFIED"
            or not isinstance(manifest.get("dataset_revision"), str)
            or not manifest.get("dataset_revision")
            or not isinstance(manifest.get("source_checkpoint"), dict)
            or not all(manifest["source_checkpoint"].get(key) for key in ("repo_id", "revision"))
            or manifest.get("action_stats_sha256") != stats_sha256
            or manifest.get("alignment") != "pre_action"):
        raise ValueError("One-shot source, action statistics or timing contract is unverified")
    evidence = manifest.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("One-shot trajectory needs source-bound alignment evidence")
    claims = set()
    for item in evidence:
        if not isinstance(item, dict) or not item.get("path"):
            raise ValueError("One-shot evidence path is missing")
        evidence_path = Path(item["path"])
        if not evidence_path.is_file() or file_sha256(evidence_path) != item.get("sha256") or not item.get("explanation"):
            raise ValueError("One-shot evidence file missing or changed")
        claims.add(item.get("claim"))
    if not {"expert_identity", "pre_action_alignment", "camera_render_alignment"} <= claims:
        raise ValueError("One-shot expert and camera alignment are not evidenced")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("One-shot manifest has no expert trajectories")
    ids, groups, states = set(), set(), {"train": set(), "validation": set(), "test": set()}
    cameras = {key: set() for key in states}
    geometries = {key: set() for key in states}
    trajectories = {key: set() for key in states}
    for row in episodes:
        required = ("episode_id", "demo_id", "original_task", "suite", "language", "camera_id",
                    "camera_geometry", "physical_state_ids", "partition", "file", "sha256", "length")
        if any(not row.get(key) for key in required) or row["partition"] not in states:
            raise ValueError("Incomplete one-shot trajectory identity or partition")
        if any(not isinstance(row[key], str) for key in ("episode_id", "demo_id", "original_task",
                                                      "suite", "language", "camera_id")):
            raise ValueError("One-shot identities and language must be strings")
        if row["episode_id"] in ids:
            raise ValueError("Conflicting one-shot episode identity")
        ids.add(row["episode_id"])
        if not isinstance(row["camera_geometry"], dict) or not {"position_m", "rotation_world_from_camera", "fovy_deg"} <= row["camera_geometry"].keys():
            raise ValueError("Missing calibrated camera geometry")
        physical = row["physical_state_ids"]
        if (not isinstance(physical, list) or any(not isinstance(value, str) or not value for value in physical)
                or len(physical) != row["length"]
                or len(set(physical)) != len(physical)):
            raise ValueError("Every pre-action step needs a unique physical-state ID")
        key = (row["original_task"], row["camera_id"])
        if row["partition"] == "train":
            if key in groups:
                raise ValueError("One-shot training permits one demonstration per task/camera")
            groups.add(key)
        data_path = Path(row["file"])
        if not data_path.is_absolute():
            data_path = path.parent / data_path
        if not data_path.is_file() or file_sha256(data_path) != row["sha256"]:
            raise ValueError("One-shot trajectory bytes missing or changed")
        with np.load(data_path, allow_pickle=False) as data:
            if set(data.files) != {"rgb", "actions", "state"}:
                raise ValueError("Expected RGB, raw expert actions, and native processor state")
            if (data["rgb"].shape != (row["length"], 256, 256, 3) or data["rgb"].dtype != np.uint8
                    or data["actions"].shape != (row["length"], ACTION_DIM)
                    or data["state"].shape != (row["length"], 8)
                    or not np.isfinite(data["actions"]).all() or not np.isfinite(data["state"]).all()):
                raise ValueError("One-shot image, action or processor-state arrays differ from native contract")
        partition = row["partition"]
        states[partition].update(physical)
        trajectories[partition].add(row["demo_id"])
        cameras[partition].add(row["camera_id"])
        geometries[partition].add(json.dumps(row["camera_geometry"], sort_keys=True))
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if states[left] & states[right] or trajectories[left] & trajectories[right]:
            raise ValueError("One-shot physical state or trajectory leaks across partitions")
    if not states["train"] or not states["test"]:
        raise ValueError("One-shot protocol needs train and test physical states")
    if manifest.get("evaluation_camera_protocol") == "unseen_camera" and (
        cameras["train"] & cameras["test"] or geometries["train"] & geometries["test"]
    ):
        raise ValueError("Unseen-camera test shares adaptation camera identity or geometry")
    if manifest.get("evaluation_camera_protocol") not in {"seen_camera", "unseen_camera"}:
        raise ValueError("Camera evaluation protocol must be explicit")
    return manifest


def iter_one_shot_samples(path, stats, *, partition="train"):
    """Yield native eight-step labels from a separately verified one-shot manifest."""
    import numpy as np
    manifest = audit_one_shot_manifest(path, stats_sha256=sha_stats(stats))
    for row in manifest["episodes"]:
        if row["partition"] != partition:
            continue
        data_path = Path(row["file"])
        if not data_path.is_absolute():
            data_path = Path(path).resolve().parent / data_path
        with np.load(data_path, allow_pickle=False) as data:
            rgb, actions, state = (data[key].copy() for key in ("rgb", "actions", "state"))
        for index in range(row["length"]):
            chunk, valid = chunk_labels(actions, index)
            yield {"rgb": rgb[index], "state": state[index], "language": row["language"],
                   "token_ids": [token for action in chunk for token in encode_action(action, stats)],
                   "valid_positions": valid, "episode_id": row["episode_id"], "demo_id": row["demo_id"],
                   "timestep": index, "original_task": row["original_task"], "camera": row["camera_id"],
                   "physical_state_id": row["physical_state_ids"][index]}


def sha_stats(stats):
    """Stable hash of the checkpoint's native action statistics."""
    return hashlib.sha256(json.dumps(stats, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
