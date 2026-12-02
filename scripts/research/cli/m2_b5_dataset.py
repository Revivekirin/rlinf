"""Pinned, minimal CrossView acquisition and exploratory B5 conversion.

The published source lacks camera geometry, simulator-state identity, and
authenticated success/timing evidence. This utility never emits VERIFIED data.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[3]
REPO = "Bingqiii/LIBERO-CrossView-Pairs"
REVISION = "591d0a05a21071bcab17309d6d58271a1a092bd0"
CHECKPOINT = "RLinf/RLinf-OpenVLAOFT-LIBERO-130"
CHECKPOINT_REVISION = "473954241c8148bc9a1bf9ed547a74523e4a7d41"
STATS_BLOB = "dbfd87618b0287c153169913e854e58b493587ec"
TASKS = {
    10: ("libero_goal", 0, "open_the_middle_drawer_of_the_cabinet"),
    20: ("libero_object", 0, "pick_up_the_alphabet_soup_and_place_it_in_the_basket"),
    35: ("libero_spatial", 1, "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate"),
}
SOURCE_SHA = {
    450: (18068128, "5c7e73de3c898a523a2ff659eb17ffac67f20bfa5614d4e5a0b2b17d0a5933fd"),
    900: (26647061, "061b25b002f82693d66a275ec881e0862167c27c9ac2647e9a0a4c46c71ef4a4"),
    1575: (19819587, "18d29fcf16fb5635b4fb4441cfd6191addb8c22237f0a33aa9a536859e18cd1e"),
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def paths(root):
    base = root.resolve() / "datasets/m2_b5"
    return base, base / "staging", base / "selected", base / "manifests"


def url(path):
    return f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path}"


def fetch_bytes(address):
    with urllib.request.urlopen(address, timeout=90) as response:
        return response.read()


def inspect(root):
    _, _, _, manifests = paths(root)
    if (manifests / "selection.json").exists():
        raise ValueError("Selection is already frozen; refusing to overwrite")
    tasks_bytes = fetch_bytes(url("meta/tasks.jsonl"))
    episodes_bytes = fetch_bytes(url("meta/episodes.jsonl"))
    info_bytes = fetch_bytes(url("meta/info.json"))
    stats_url = f"https://huggingface.co/{CHECKPOINT}/resolve/{CHECKPOINT_REVISION}/dataset_statistics.json"
    stats_bytes = fetch_bytes(stats_url)
    blob = hashlib.sha1(b"blob " + str(len(stats_bytes)).encode() + b"\0" + stats_bytes).hexdigest()
    if blob != STATS_BLOB:
        raise ValueError("Pinned checkpoint action statistics changed")
    tasks = {x["task_index"]: x["task"] for x in map(json.loads, tasks_bytes.splitlines())}
    episodes = list(map(json.loads, episodes_bytes.splitlines()))
    info = json.loads(info_bytes)
    if info["total_episodes"] != 2000 or info["total_tasks"] != 40 or info["splits"]["train"] != "0:1800":
        raise ValueError("Remote episode layout changed")
    source = json.loads((root / "outputs/research/R2B/r2b-independent-20261130T055801Z-3655414/manifest.json").read_text())
    exposed = {tuple((c["task"]["suite"], c["task"]["original_id"], c["task"]["name"]))
               for c in source["independent"]["cases"] if c["subset"] == "new_states"}
    if exposed != set(TASKS.values()):
        raise ValueError("Original B5 task identities differ from exposed R2 manifest")
    selection = []
    for task_index, identity in TASKS.items():
        candidates = sorted((e for e in episodes if e["tasks"] == [tasks[task_index]]
                             and e["episode_index"] < 1800), key=lambda e: e["episode_index"])
        if len(candidates) != 45:
            raise ValueError("Unexpected number of train episodes for original task")
        episode = candidates[0]  # Frozen rule; independent of policy outcomes.
        index = episode["episode_index"]
        if index not in SOURCE_SHA:
            raise ValueError("Pinned candidate selection changed")
        filename = f"data/chunk-{index // 1000:03d}/episode_{index:06d}.parquet"
        size, sha = SOURCE_SHA[index]
        selection.append({"task_index": task_index, "suite": identity[0],
                          "original_id": identity[1], "original_task": identity[2],
                          "language": tasks[task_index], "episode_index": index,
                          "length": episode["length"], "source_file": filename,
                          "source_size": size, "source_sha256": sha,
                          "camera": "perturbed_unknown_C1_C2_C3", "partition": "train"})
    manifests.mkdir(parents=True, exist_ok=True)
    for name, raw in (("tasks.jsonl", tasks_bytes), ("episodes.jsonl", episodes_bytes),
                      ("info.json", info_bytes), ("grpo-dataset_statistics.json", stats_bytes)):
        with (manifests / name).open("xb") as f:
            f.write(raw)
    manifest = {"schema": 1, "status": "PROVISIONAL", "gate_a": "BLOCKED",
                "source_repo": REPO, "source_revision": REVISION,
                "selection_rule": "lowest episode_index in source train split per three exposed original tasks",
                "selection_seed": 3101, "selection_seed_used_for_ranking": False,
                "source_checkpoint": {"repo_id": CHECKPOINT, "revision": CHECKPOINT_REVISION},
                "metadata_sha256": {name: digest(manifests / name) for name in
                                    ("tasks.jsonl", "episodes.jsonl", "info.json", "grpo-dataset_statistics.json")},
                "episodes": selection,
                "unverified": ["expert_success", "pre_action_timing", "same_simulator_state",
                               "camera_category_and_geometry", "evaluation_geometry_disjointness"]}
    write_new(manifests / "selection.json", manifest)
    print(json.dumps({"selection": str(manifests / "selection.json"), "episodes": selection,
                      "total_bytes": sum(x["source_size"] for x in selection)}, indent=2))


def selected(root):
    _, _, _, manifests = paths(root)
    m = json.loads((manifests / "selection.json").read_text())
    if m["source_repo"] != REPO or m["source_revision"] != REVISION or len(m["episodes"]) != 3:
        raise ValueError("Frozen selection mismatch")
    for name, sha in m["metadata_sha256"].items():
        if digest(manifests / name) != sha:
            raise ValueError("Metadata changed: " + name)
    return m


def download(root, *, minimal):
    _, staging, _, _ = paths(root)
    rows = selected(root)["episodes"][:1] if minimal else selected(root)["episodes"]
    total = sum(x["source_size"] for x in rows if not (staging / x["source_file"]).exists())
    free = shutil.disk_usage(staging.parent).free
    for row in rows:
        dest = staging / row["source_file"]
        print(json.dumps({"repo": REPO, "commit": REVISION, "source_file": row["source_file"],
                          "bytes": row["source_size"], "estimated_total_bytes": total,
                          "available_bytes": free, "destination": str(dest.resolve())}), flush=True)
    if free < 3 * total:
        raise ValueError("Insufficient space for source plus extracted episodes")
    for row in rows:
        dest = staging / row["source_file"]
        if dest.exists():
            if dest.is_symlink() or dest.stat().st_size != row["source_size"] or digest(dest) != row["source_sha256"]:
                raise ValueError("Existing source file differs")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(".part")
        if temp.exists():
            raise ValueError("Unreviewed partial file exists")
        with urllib.request.urlopen(url(row["source_file"]), timeout=90) as source, temp.open("xb") as target:
            shutil.copyfileobj(source, target, 1024 * 1024)
        if temp.stat().st_size != row["source_size"] or digest(temp) != row["source_sha256"]:
            raise ValueError("Downloaded file size/hash mismatch; preserving partial file")
        temp.rename(dest)


def extract(root, *, minimal):
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image
    from scripts.research.data.action_labels import chunk_labels, encode_action

    _, staging, out, manifests = paths(root)
    m = selected(root)
    stats = json.loads((manifests / "grpo-dataset_statistics.json").read_text())["libero_130_no_noops_trajall"]["action"]
    rows = m["episodes"][:1] if minimal else m["episodes"]
    result = []
    for row in rows:
        source = staging / row["source_file"]
        if source.is_symlink() or digest(source) != row["source_sha256"]:
            raise ValueError("Pinned source file unavailable or changed")
        table = pq.read_table(source)
        if table.num_rows != row["length"] or set(table.column_names) != {
            "observation.images.front", "observation.images.perturbed", "observation.state",
            "action", "timestamp", "frame_index", "episode_index", "index", "task_index"}:
            raise ValueError("Source Parquet schema or length mismatch")
        values = {name: table[name].to_pylist() for name in table.column_names}
        T = row["length"]
        if (values["frame_index"] != list(range(T)) or
                values["episode_index"] != [row["episode_index"]] * T or
                values["task_index"] != [row["task_index"]] * T or
                len(set(values["index"])) != T or
                any(abs(float(t) - i / 10) > 1e-4 for i, t in enumerate(values["timestamp"]))):
            raise ValueError("Source frame, episode, task or timestamp sequence invalid")
        actions = np.asarray(values["action"], dtype=np.float32)
        state = np.asarray(values["observation.state"], dtype=np.float32)
        if actions.shape != (T, 7) or state.shape != (T, 8) or not np.isfinite(actions).all() or not np.isfinite(state).all():
            raise ValueError("Source actions/state are invalid")
        rgb = []
        for item in values["observation.images.perturbed"]:
            if not isinstance(item, dict) or not item.get("bytes"):
                raise ValueError("Missing inline perturbed RGB")
            with Image.open(io.BytesIO(item["bytes"])) as image:
                image.load()
                if image.size != (256, 256):
                    raise ValueError("Unexpected scene camera image size")
                rgb.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
        rgb = np.stack(rgb)
        if rgb.shape != (T, 256, 256, 3):
            raise ValueError("Decoded RGB shape mismatch")
        for i in range(T):
            chunk, mask = chunk_labels(actions, i)
            tokens = [token for action in chunk for token in encode_action(action, stats)]
            if len(tokens) != 56 or len(mask) != 56 or sum(mask) != 7 * min(8, T - i):
                raise ValueError("Native token or terminal mask mismatch")
        out.mkdir(parents=True, exist_ok=True)
        dest = out / f"episode_{row['episode_index']:06d}.npz"
        if dest.exists():
            raise ValueError("Selected episode already exists; refusing overwrite")
        np.savez_compressed(dest, rgb=rgb, actions=actions, state=state)
        result.append({**row, "selected_file": str(dest.resolve()), "selected_sha256": digest(dest),
                       "selected_bytes": dest.stat().st_size, "decoded_frames": T,
                       "label_validation": "PASS", "terminal_mask_validation": "PASS",
                       "timing": "INFERRED", "expert_success": "UNVERIFIED",
                       "same_simulator_state": "UNVERIFIED", "camera_geometry": "UNVERIFIED"})
    name = "minimal-extraction.json" if minimal else "full-extraction.json"
    write_new(manifests / name, {"schema": 1, "status": "PROVISIONAL", "source_selection_sha256": digest(manifests / "selection.json"),
                                  "episodes": result})
    print(json.dumps({"manifest": str(manifests / name), "episodes": len(result),
                      "frames": sum(x["decoded_frames"] for x in result)}, indent=2))


def validate(root, *, minimal):
    import numpy as np
    from PIL import Image
    from scripts.research.data.action_labels import chunk_labels, encode_action

    _, staging, out, manifests = paths(root)
    m = selected(root)
    name = "minimal-extraction.json" if minimal else "full-extraction.json"
    x = json.loads((manifests / name).read_text())
    expected = m["episodes"][:1] if minimal else m["episodes"]
    if x["source_selection_sha256"] != digest(manifests / "selection.json") or len(x["episodes"]) != len(expected):
        raise ValueError("Selected data differs from frozen selection")
    stats = json.loads((manifests / "grpo-dataset_statistics.json").read_text())["libero_130_no_noops_trajall"]["action"]
    for row, source in zip(x["episodes"], expected):
        if any(row[k] != source[k] for k in source):
            raise ValueError("Selected episode identity changed")
        raw_dest = Path(row["selected_file"])
        dest = raw_dest.resolve()
        if raw_dest.is_symlink() or not dest.is_relative_to(out.resolve()) or digest(dest) != row["selected_sha256"]:
            raise ValueError("Selected episode path/hash invalid")
        with np.load(dest, allow_pickle=False) as data:
            if set(data.files) != {"rgb", "actions", "state"}:
                raise ValueError("Selected NPZ schema invalid")
            rgb, actions, state = (data[k] for k in ("rgb", "actions", "state"))
            T = row["length"]
            if rgb.shape != (T, 256, 256, 3) or rgb.dtype != np.uint8 or actions.shape != (T, 7) or state.shape != (T, 8) or not np.isfinite(actions).all() or not np.isfinite(state).all():
                raise ValueError("Selected array shapes or values invalid")
            for i in range(T):
                Image.fromarray(rgb[i]).verify()
                chunk, mask = chunk_labels(actions, i)
                tokens = [v for action in chunk for v in encode_action(action, stats)]
                if len(tokens) != 56 or sum(mask) != 7 * min(8, T - i):
                    raise ValueError("Selected native labels invalid")
    result = {"status": "PROVISIONAL", "gate_a": "BLOCKED", "load_without_staging": True,
              "episodes": len(expected), "frames": sum(r["length"] for r in expected),
              "blocking_evidence": m["unverified"],
              "extraction_manifest_sha256": digest(manifests / name),
              "selected_sha256": {str(r["episode_index"]): r["selected_sha256"] for r in x["episodes"]}}
    report = manifests / ("minimal-validation.json" if minimal else "full-validation.json")
    if report.exists():
        if json.loads(report.read_text()) != result:
            raise ValueError("Independent validation differs from frozen report")
    else:
        write_new(report, result)
    print(json.dumps(result, indent=2))


def final_audit(root, run_id):
    """Inspect only the three pinned source episodes; never infer missing cadence."""
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image
    from scripts.research.data.action_labels import chunk_labels, encode_action

    root = root.resolve()
    _, staging, selected_dir, manifests = paths(root)
    selection = selected(root)
    extraction = json.loads((manifests / "full-extraction.json").read_text())
    validation = json.loads((manifests / "full-validation.json").read_text())
    if (validation["extraction_manifest_sha256"] != digest(manifests / "full-extraction.json")
            or validation["episodes"] != 3 or validation["frames"] != 438
            or extraction["source_selection_sha256"] != digest(manifests / "selection.json")):
        raise ValueError("Frozen B5 extraction/validation identity changed")
    stats = json.loads((manifests / "grpo-dataset_statistics.json").read_text())["libero_130_no_noops_trajall"]["action"]
    if stats["mask"] != [True] * 6 + [False]:
        raise ValueError("Unexpected native GRPO action statistics")
    rows = []
    for source_row, extracted in zip(selection["episodes"], extraction["episodes"]):
        if any(extracted[key] != value for key, value in source_row.items()):
            raise ValueError("Source/selected episode identity mismatch")
        source_path = staging / source_row["source_file"]
        selected_path = Path(extracted["selected_file"])
        if (source_path.is_symlink() or selected_path.is_symlink()
                or not selected_path.resolve().is_relative_to(selected_dir.resolve())
                or source_path.stat().st_size != source_row["source_size"]
                or digest(source_path) != source_row["source_sha256"]
                or digest(selected_path) != extracted["selected_sha256"]):
            raise ValueError("Source or selected episode bytes changed")
        table = pq.read_table(source_path)
        expected_columns = {"observation.images.front", "observation.images.perturbed",
                            "observation.state", "action", "timestamp", "frame_index",
                            "episode_index", "index", "task_index"}
        if set(table.column_names) != expected_columns or table.num_rows != source_row["length"]:
            raise ValueError("Unexpected source schema/episode length")
        source_actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        source_state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        frames = table["frame_index"].to_pylist()
        times = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
        globals_ = table["index"].to_pylist()
        T = source_row["length"]
        if (frames != list(range(T)) or globals_ != list(range(globals_[0], globals_[0] + T))
                or table["episode_index"].to_pylist() != [source_row["episode_index"]] * T
                or table["task_index"].to_pylist() != [source_row["task_index"]] * T
                or not np.allclose(times, np.arange(T) / 10, rtol=0, atol=1e-4)
                or source_actions.shape != (T, 7) or source_state.shape != (T, 8)
                or not np.isfinite(source_actions).all() or not np.isfinite(source_state).all()
                or not np.isin(source_actions[:, 6], [-1.0, 1.0]).all()):
            raise ValueError("Frame, timestamp, action, state or gripper contract failed")
        with np.load(selected_path, allow_pickle=False) as data:
            if (set(data.files) != {"rgb", "actions", "state"}
                    or not np.array_equal(data["actions"], source_actions)
                    or not np.array_equal(data["state"], source_state)):
                raise ValueError("Selected actions/state differ from source")
            selected_rgb = data["rgb"]
            if selected_rgb.shape != (T, 256, 256, 3) or selected_rgb.dtype != np.uint8:
                raise ValueError("Selected RGB contract failed")
            pair_different = 0
            for index, (nominal, perturbed) in enumerate(zip(
                    table["observation.images.front"].to_pylist(),
                    table["observation.images.perturbed"].to_pylist())):
                with Image.open(io.BytesIO(nominal["bytes"])) as image:
                    nominal_rgb = np.asarray(image.convert("RGB"))
                with Image.open(io.BytesIO(perturbed["bytes"])) as image:
                    perturbed_rgb = np.asarray(image.convert("RGB"))
                if (nominal_rgb.shape != (256, 256, 3)
                        or not np.array_equal(perturbed_rgb, selected_rgb[index])):
                    raise ValueError("Source/selected RGB mismatch")
                pair_different += int(not np.array_equal(nominal_rgb, perturbed_rgb))
                chunk, valid = chunk_labels(source_actions, index)
                tokens = [token for action in chunk for token in encode_action(action, stats)]
                if len(tokens) != 56 or len(valid) != 56 or sum(valid) != 7 * min(8, T - index):
                    raise ValueError("Native action chunk/mask failed")
        delta = np.diff(source_state[:, :3].astype(np.float64), axis=0)
        def corr(action):
            return [(float(np.corrcoef(action[:, axis], delta[:, axis])[0, 1])
                     if np.std(action[:, axis]) and np.std(delta[:, axis]) else None)
                    for axis in range(3)]
        rows.append({"episode_index": source_row["episode_index"], "task_index": source_row["task_index"],
                     "original_task": source_row["original_task"], "length": T,
                     "source_sha256": source_row["source_sha256"],
                     "selected_sha256": extracted["selected_sha256"],
                     "frame_continuity": "PASS", "timestamp_formula": "frame_index / 10",
                     "timestamp_spacing_seconds": 0.1, "native_action_step_spacing": "UNVERIFIED",
                     "gripper_values": sorted(set(float(value) for value in source_actions[:, 6])),
                     "action_first_six_min": source_actions[:, :6].min(axis=0).astype(float).tolist(),
                     "action_first_six_max": source_actions[:, :6].max(axis=0).astype(float).tolist(),
                     "source_action_coordinate_frame": "UNVERIFIED",
                     "rlinf_gripper_transform": "-1 to 1; +1 to 0",
                     "paired_rgb_different_frames": pair_different,
                     "action_t_state_delta_correlation": corr(source_actions[:-1, :3]),
                     "action_t_plus_1_state_delta_correlation": corr(source_actions[1:, :3]),
                     "native_8x7_chunk_and_terminal_mask": "PASS"})
    r1_path = root / "outputs/research/R1/r1-capture-20261127T063211Z-3098626/dataset.json"
    r2_path = root / "outputs/research/R2B/r2b-independent-20261130T055801Z-3655414/manifest.json"
    m2_plan_path = root / "configs/research/m2_baselines.json"
    r1 = json.loads(r1_path.read_text())
    r2 = json.loads(r2_path.read_text())
    r1_tasks = {f"{observation['task']['suite']}/{observation['task']['name']}"
                for observation in r1["observations"].values()}
    r2_tasks = {f"{case['task']['suite']}/{case['task']['name']}"
                for case in r2["independent"]["cases"]}
    adapted_tasks = {f"{row['suite']}/{row['original_task']}" for row in selection["episodes"]}
    if adapted_tasks != r1_tasks or not adapted_tasks <= r2_tasks:
        raise ValueError("B5 original-task selection differs from exposed R1/R2 task schedule")
    if not run_id.startswith("m2-b5-audit-") or "/" in run_id or ".." in run_id:
        raise ValueError("Expected a simple immutable M2-B5 audit run ID")
    output = root / "outputs/research/M2" / run_id
    if not output.resolve().is_relative_to((root / "outputs/research/M2").resolve()):
        raise ValueError("Audit output must stay under immutable M2 runs")
    output.mkdir(parents=True, exist_ok=False)
    result = {"schema": 1, "status": "BLOCKED", "readiness": "BLOCKED",
              "training_executed": False, "source_repo": REPO, "source_revision": REVISION,
              "selection_sha256": digest(manifests / "selection.json"),
              "extraction_sha256": digest(manifests / "full-extraction.json"),
              "validation_sha256": digest(manifests / "full-validation.json"),
              "r1_dataset_sha256": digest(r1_path), "r2_manifest_sha256": digest(r2_path),
              "m2_baseline_plan_sha256": digest(m2_plan_path),
              "episodes": rows, "known_task_overlap_with_exposed_r2": sorted(adapted_tasks & r2_tasks),
              "known_tasks_without_b5_adaptation": sorted(r2_tasks - adapted_tasks),
              "physical_state_overlap": "UNVERIFIED", "trajectory_overlap": "UNVERIFIED",
              "camera_geometry": "UNVERIFIED", "camera_fixed_per_episode": "UNVERIFIED",
              "unseen_camera_transfer": "UNVERIFIED", "rgb_orientation_vs_native_rlinf": "UNVERIFIED",
              "expert_success_specific_episodes": "UNVERIFIED",
              "source_bound_pre_action_alignment": "UNVERIFIED",
              "action_frequency_vs_native_20hz": "UNRESOLVED",
              "reason": "10 FPS metadata does not establish whether consecutive rows are consecutive native LIBERO control actions; no producer code or source step mapping is present",
              "m2_sealed_policy_outcomes_opened": False}
    write_new(output / "audit.json", result)
    print(json.dumps({"output": str(output / "audit.json"), "status": result["status"],
                      "reason": result["reason"], "episodes": len(rows)}, indent=2))


def cleanup_plan(root):
    _, staging, _, manifests = paths(root)
    validate(root, minimal=False)
    # Source Parquet remains evidence for unresolved timing, geometry and success.
    plan = {"schema": 1, "status": "BLOCKED", "staging_root": str(staging.resolve()),
            "selection_sha256": digest(manifests / "selection.json"), "eligible_files": [],
            "reclaimable_bytes": 0,
            "reason": "Source files remain necessary while expert success, timing, and camera geometry are unresolved"}
    write_new(manifests / "cleanup-plan.json", plan)
    helper = '''#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd -P)"
cd "$ROOT"
%s
exec "${B5_PYTHON:-python3}" -B -m scripts.research.cli.m2_b5_dataset cleanup-check --root "$ROOT"%s
'''
    for name, guard, flag in (("cleanup-dry-run.sh", '[[ "$#" -eq 0 ]] || { echo "No arguments accepted" >&2; exit 2; }', ""),
                              ("cleanup-confirmed.sh", '[[ "$#" -eq 1 && "$1" == "--confirm" ]] || { echo "Explicit --confirm required" >&2; exit 2; }', " --confirm")):
        path = manifests / name
        with path.open("x") as f:
            f.write(helper % (guard, flag))
        path.chmod(0o755)
    print(json.dumps(plan, indent=2))


def cleanup_check(root, *, confirm):
    _, staging, _, manifests = paths(root)
    plan = json.loads((manifests / "cleanup-plan.json").read_text())
    if plan["staging_root"] != str(staging.resolve()) or plan["selection_sha256"] != digest(manifests / "selection.json") or plan["eligible_files"]:
        raise ValueError("Cleanup plan differs from guarded zero-deletion plan")
    validate(root, minimal=False)
    expected = {str((staging / row["source_file"]).resolve()): row for row in selected(root)["episodes"]}
    actual = {str(path.resolve()): path for path in staging.rglob("*") if path.is_file() or path.is_symlink()}
    if set(actual) != set(expected):
        raise ValueError("Unexpected or missing staging files")
    for name, path in actual.items():
        row = expected[name]
        if path.is_symlink() or not path.resolve().is_relative_to(staging.resolve()) or path.stat().st_size != row["source_size"] or digest(path) != row["source_sha256"]:
            raise ValueError("Staging path, size or hash changed: " + name)
    print(json.dumps({"eligible_files": [], "reclaimable_bytes": 0, "status": "BLOCKED",
                      "reason": plan["reason"]}, indent=2))
    if confirm:
        raise SystemExit("Confirmed deletion refused: no eligible files while source provenance is unresolved")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("inspect", "download", "extract", "validate", "audit-final", "cleanup-plan", "cleanup-check"):
        p = sub.add_parser(command)
        p.add_argument("--root", type=Path, default=ROOT)
        if command == "audit-final":
            p.add_argument("--run-id", required=True)
        if command in ("download", "extract", "validate"):
            p.add_argument("--minimal", action="store_true")
        if command == "cleanup-check":
            p.add_argument("--confirm", action="store_true")
    a = parser.parse_args()
    if a.command == "inspect": inspect(a.root)
    elif a.command == "download": download(a.root, minimal=a.minimal)
    elif a.command == "extract": extract(a.root, minimal=a.minimal)
    elif a.command == "validate": validate(a.root, minimal=a.minimal)
    elif a.command == "audit-final": final_audit(a.root, a.run_id)
    elif a.command == "cleanup-plan": cleanup_plan(a.root)
    else: cleanup_check(a.root, confirm=a.confirm)


if __name__ == "__main__":
    main()
