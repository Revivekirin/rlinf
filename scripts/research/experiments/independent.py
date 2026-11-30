"""Gate D preregistration, outcome-free simulator sealing and study accounting."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.common.integrity import array_hash, sha
from scripts.research.core.artifacts import write_json
from scripts.research.data.camera_pairs import load_arrays, save_arrays, validate_pair
from scripts.research.experiments.module_rollback import hash_object
from scripts.research.models.checkpoint import read_json

CANDIDATES = (
    "vision_backbone.featurizer.blocks.2.norm2",
    "language_model.model.layers.8.self_attn.v_proj",
    "language_model.model.layers.29.mlp.down_proj",
    "projector.fc3",
)
CONTROLS = [{"label": role, "policy": role, "group": None, "alpha": None} for role in ("sft", "grpo")]


def choose_candidates(selection):
    candidates = {row["group"]: row for row in selection["candidates"]}
    result = []
    for group in CANDIDATES:
        row = candidates.get(group)
        if row is None or row["alpha"] != 0 or not row["effective_changed"]:
            raise ValueError(f"Gate C did not seal an effective alpha=0 candidate: {group}")
        result.append(row)
    return result


def protocol(root, replay, diagnostic, selection, config, gate_c_seconds=None):
    from scripts.research.experiments.closed_loop import validate_closed_loop
    from scripts.research.data.simulator_state import PLUS_COMMIT
    from scripts.benchmark.plus_manifest import content_hash

    validated = validate_closed_loop(diagnostic, replay)
    if (validated["status"], validated["episodes"]) != ("DIAGNOSTIC_PASS", 60):
        raise ValueError("Independent evaluation requires all 60 sealed diagnostic episodes")
    previous = read_json(diagnostic / "manifest.json")
    if previous["selection"] != selection:
        raise ValueError("Gate C selection is inconsistent with authenticated R2-A")
    refs = choose_candidates(previous["selection"])
    dataset = read_json(replay / "dataset.json")
    trials = config["trials"]
    if (config["schema"] != 1 or len(set(trials)) < 2 or len(set(trials)) != len(trials)
            or any(type(i) is not int or i < 0 for i in trials)
            or not 0 < config["horizon"] <= 520 or config["settling_steps"] != 15
            or not 12 <= config["max_batch_episodes"] <= 24
            or not 0 < config["max_projected_wall_seconds"] <= 86400):
        raise ValueError("Invalid independent evaluation budget or protocol")
    known = {}
    observed_states, observed_cameras = set(), set()
    for row in dataset["observations"].values():
        task = row["task"]
        identity = (task["suite"], task["original_id"], task["name"])
        known[identity] = task
        observed_states.add((task["suite"], task["name"], row["trial"]))
        if row["variant"]:
            observed_cameras.add((task["suite"], row["variant"]["id"]))
    if len(known) != 3 or len(config["new_tasks"]) != 3:
        raise ValueError("Expected two three-task subsets")
    for suite, ident, name in config["new_tasks"]:
        if any(old[0] == suite and (old[1] == ident or old[2] == name) for old in known):
            raise ValueError("New task overlaps screening tasks")
    if {t[0] for t in config["new_tasks"]} != {t[0] for t in known}:
        raise ValueError("New-task subset must match the screened suites")

    plus = root / "upstream/LIBERO-plus/libero/libero"
    catalog = plus / "benchmark/task_classification.json"
    catalog_rows = read_json(catalog)
    split = root / "manifests/libero_plus"
    heldout = read_json(split / "heldout_v1.json")
    pilot = read_json(split / "pilot_v1.json")
    for source in (heldout, pilot):
        if (source["benchmark_revision"] != PLUS_COMMIT or source["classification_sha256"] != sha(catalog)
                or source["manifest_content_sha256"] != content_hash(source)
                or source["task_map_sha256"] != sha(plus / "benchmark/libero_suite_task_map.py")):
            raise ValueError("PLUS split provenance mismatch")
    pilot_keys = {(row["suite"], row["task_id"]) for row in pilot["tasks"]}
    excluded = pilot_keys | observed_cameras
    cases = []
    for subset, tasks in (("new_states", sorted(known)), ("new_tasks", config["new_tasks"])):
        for suite, ident, task in tasks:
            pattern = re.compile(re.escape(task) + r"_view_((?:-?\d+_){4}-?\d+)_initstate_0$")
            pool = [row for row in heldout["tasks"] if row["suite"] == suite and row["original_task"] == task
                    and row["perturbation_category"] == "Camera Viewpoints" and pattern.fullmatch(row["task_name"])
                    and (suite, row["task_id"]) not in excluded]
            verified = {row["id"]: row for row in catalog_rows[suite]}
            for row in pool:
                entry = verified[row["task_id"]]
                if (entry["name"], entry["category"], entry["difficulty_level"]) != (
                    row["task_name"], "Camera Viewpoints", row["difficulty_level"]
                ):
                    raise ValueError("Heldout camera classification drift")
            if not pool:
                raise ValueError(f"No unseen camera geometry identifier for {suite}/{task}")
            selected = min(pool, key=lambda row: (abs(row["difficulty_level"] - 4), row["task_id"]))
            variant = dict(verified[selected["task_id"]],
                           parameters=list(map(int, pattern.fullmatch(selected["task_name"])[1].split("_"))))
            for trial in trials:
                if (suite, task, trial) in observed_states:
                    raise ValueError("Independent trial overlaps R1/R2-A")
                state_id = f"{suite}-t{ident:02d}-s{trial:02d}"
                source = {"bddl": f"bddl_files/{suite}/{task}.bddl", "init": f"init_files/{suite}/{task}.pruned_init",
                          "seed": config["simulator_seed"], "settling_steps": config["settling_steps"]}
                for key in ("bddl", "init"):
                    source[key + "_sha256"] = sha(plus / source[key])
                cases.append({"state_id": state_id, "subset": subset, "trial": trial, "variant": variant,
                              "task": {"suite": suite, "original_id": ident, "name": task}, "source": source})
    if len({row["state_id"] for row in cases}) != len(cases):
        raise ValueError("Duplicate independent physical state IDs")
    n = len(cases) * 2 * (len(refs) + 2)
    if n > min(216, config["max_episodes"]) or n * config["horizon"] > min(112320, config["max_steps"]):
        raise ValueError("Independent design exceeds episode/step budget")
    statuses = [read_json(path) for path in (diagnostic / "episodes").glob("*/status.json")]
    steps = sum(row["steps"] for row in statuses)
    queries = sum(len(row["query_inputs"]) for row in statuses)
    if len(statuses) != 60 or not steps or not queries:
        raise ValueError("Gate C timing denominators are incomplete")
    budget = {"episodes": n, "step_cap": n * config["horizon"], "gate_c_steps": steps,
              "gate_c_queries": queries, "projected_steps": n * steps / 60,
              "projected_queries": n * queries / 60,
              "projected_wall_seconds": n * gate_c_seconds / 60 if gate_c_seconds else None,
              "gate_c_wall_seconds": gate_c_seconds}
    if budget["projected_wall_seconds"] is not None and budget["projected_wall_seconds"] > config["max_projected_wall_seconds"]:
        raise ValueError("Projected independent wall time exceeds the preregistered budget")
    return {"schema": 1, "config": config, "checkpoints": selection["checkpoints"], "candidates": refs,
            "r1_sha256": sha(replay / "status.json"), "r1_dataset_sha256": sha(replay / "dataset.json"),
            "diagnostic_run": diagnostic.name, "diagnostic_manifest_sha256": sha(diagnostic / "manifest.json"),
            "diagnostic_episodes_sha256": hash_object(sorted(
                (path.parent.name, sha(path)) for path in (diagnostic / "episodes").glob("*/status.json"))),
            "heldout_sha256": sha(split / "heldout_v1.json"), "pilot_sha256": sha(split / "pilot_v1.json"),
            "builder_sha256": sha(Path(__file__)), "cases": cases, "budget": budget,
            "scope": "New to R1/R2-A/Gate C screening; historical nominal or external exposure not excluded"}


def prepare(out, plan, open_case, replay, r1):
    """Seal measured geometry and starts before any model policy is loaded."""
    if (out / "initializations.json").is_file():
        return verify_initializations(out, plan)
    with TemporaryDirectory(prefix="initializations-", dir=out) as staging:
        stage = Path(staging)
        collect_initializations(stage, plan, open_case, r1)
        verify_initializations(stage, plan)
        (stage / "initializations").rename(out / "initializations")
        (stage / "initializations.json").rename(out / "initializations.json")
        (stage / "initializations-seal.json").rename(out / "initializations-seal.json")
    return verify_initializations(out, plan)


def collect_initializations(out, plan, open_case, r1):
    directory = out / "initializations"
    directory.mkdir()
    observed_hashes = {row["data"]["arrays"]["state_qpos"]["sha256"] for row in r1["observations"].values()}
    observed_init = {row["source"]["selected_init_sha256"] for row in r1["observations"].values()}
    observed_geometry = {(row["task"]["suite"], row["task"]["name"], hash_object(row["camera"]))
                         for row in r1["observations"].values() if row["variant"]}
    records = {}
    for spec in plan["cases"]:
        state = spec["state_id"]
        for view in ("id", "ood"):
            label = "canonical" if view == "id" else f"plus-{spec['variant']['id']}"
            obs = dict(spec, camera_id=label, observation_id=f"{state}-{label}",
                       variant=spec["variant"] if view == "ood" else None)
            with open_case({"observation": obs}, preparing=True) as (_, alignment, measured, arrays):
                if (measured["source"]["selected_init_sha256"] in observed_init
                        or array_hash(arrays["state_qpos"]) in observed_hashes):
                    raise ValueError(f"Regenerated state overlaps R1: {state}")
                geometry = (obs["task"]["suite"], obs["task"]["name"], hash_object(measured["camera"]))
                if view == "ood" and geometry in observed_geometry:
                    raise ValueError(f"Shifted pose overlaps screened camera geometry: {state}")
                file = directory / f"{obs['observation_id']}.npz"
                measured["data"] = save_arrays(file, arrays)
                records[obs["observation_id"]] = {"observation": measured, "alignment": alignment}
    write_json(out / "initializations.json", records)
    write_json(out / "initializations-seal.json", {"sha256": sha(out / "initializations.json")})


def verify_initializations(out, plan):
    path = out / "initializations.json"
    if read_json(out / "initializations-seal.json")["sha256"] != sha(path):
        raise ValueError("Independent initialization seal mismatch")
    records = read_json(path)
    result = {}
    starts = set()
    for spec in plan["cases"]:
        pair_id = spec["state_id"] + f"-plus-{spec['variant']['id']}"
        ids = (spec["state_id"] + "-canonical", pair_id)
        entries = [records[key] for key in ids]
        if entries[0]["alignment"]["controller_sha256"] != entries[1]["alignment"]["controller_sha256"]:
            raise ValueError("Regenerated controller differs within pair")
        observations = [entry["observation"] for entry in entries]
        for index, observation in enumerate(observations):
            if (any(observation[key] != spec[key] for key in ("state_id", "task", "trial", "subset"))
                    or observation["variant"] != (spec["variant"] if index else None)
                    or observation["observation_id"] != ids[index]
                    or any(observation["source"][key] != value for key, value in spec["source"].items())):
                raise ValueError("Independent initialization does not match the frozen case")
        arrays = [load_arrays(out / "initializations", obs["data"]) for obs in observations]
        validate_pair(*observations, *arrays)
        initial_id = (spec["task"]["suite"], spec["task"]["name"], array_hash(arrays[0]["state_qpos"]))
        if initial_id in starts:
            raise ValueError("Repeated settled physical state within an original task")
        starts.add(initial_id)
        for entry, values in zip(entries, arrays):
            alignment = entry["alignment"]
            if (alignment["state_sha256"] != {key: array_hash(value) for key, value in values.items()
                                               if key.startswith("state_")}
                    or alignment["rgb_sha256"] != array_hash(values["main_image_policy"])
                    or alignment["model_sha256"] != entry["observation"]["model_sha256"]):
                raise ValueError("Independent initialization hashes differ from captured arrays")
        for index, obs in enumerate(observations):
            for condition in CONTROLS + [dict(label=row["group"], policy="grpo", group=row["group"], alpha=0.0)
                                         for row in plan["candidates"]]:
                row = {"pair_id": pair_id, "view": ("id", "ood")[index], "observation": obs,
                       "condition": condition, "pair_severity": spec["variant"]["difficulty_level"],
                       "subset": spec["subset"], "seed": plan["config"]["policy_seed"],
                       "horizon": plan["config"]["horizon"]}
                result[hash_object(row)] = row
    if len(records) != len(plan["cases"]) * 2 or len(result) != plan["budget"]["episodes"]:
        raise ValueError("Independent initialization or episode count mismatch")
    return result


def engineering_ids(cases):
    state = next(iter(cases.values()))["observation"]["state_id"]
    return {key for key, case in cases.items() if case["observation"]["state_id"] == state}
