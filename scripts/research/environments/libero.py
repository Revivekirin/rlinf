"""R1-aligned simulator regeneration and camera-controlled continuation."""

from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from scripts.common.integrity import array_hash, sha
from scripts.research.data.camera_pairs import load_arrays
from scripts.research.data.simulator_state import (
    camera_config, model_fingerprint, require_same_state, simulator, snapshot, update_camera,
)


def controller_state(controller):
    values = {}
    for key, value in vars(controller).items():
        if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
            values[key] = array_hash(value)
        elif isinstance(value, (int, bool, float, str, type(None))):
            values[key] = value
    if not {"goal_pos", "goal_ori"} <= values.keys():
        raise ValueError("Cannot capture OSC pose goals")
    return values


class LiberoReplay:
    def __init__(self, env, raw, image, quat_axis):
        self.env, self.raw = env, raw
        self.image, self.quat_axis = image, quat_axis

    def observation(self):
        raw = self.raw
        return (np.ascontiguousarray(self.image(raw)), np.concatenate((
            raw["robot0_eef_pos"], self.quat_axis(raw["robot0_eef_quat"].copy()),
            raw["robot0_gripper_qpos"],
        )))

    def advance(self, action):
        self.raw, _, _, _ = self.env.step(action)

    def success(self):
        return bool(self.env.check_success())

    def state(self):
        return np.asarray(self.env.get_sim_state()).copy()


def environment_factory(root, assets, staging, replay, dataset):
    staging = Path(staging)
    plus = root / "upstream/LIBERO-plus/libero/libero"
    create, problem_info, image, quat_axis, suite, torch = simulator(plus, staging, assets, staging)
    from importlib.metadata import version
    from mujoco import __version__ as mujoco_version, mj_camlight

    if (version("robosuite"), mujoco_version) != (
        dataset["simulator"]["robosuite"], dataset["simulator"]["mujoco"],
    ):
        raise ValueError("Simulator versions differ from the sealed R1 environment")

    @contextmanager
    def open_case(case):
        obs = case["observation"]
        source = obs["source"]
        bddl, initial = plus / source["bddl"], plus / source["init"]
        if sha(bddl) != source["bddl_sha256"] or sha(initial) != source["init_sha256"]:
            raise ValueError("R1 task or initialization files changed")
        seed = source["seed"]
        random.seed(seed)
        np.random.seed(seed)
        options = dict(camera_heights=256, camera_widths=256, hard_reset=False)
        config = suite.load_controller_config(default_controller="OSC_POSE")
        config = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in config.items()}
        if config != obs["controller"]["config"] or obs["controller"]["frequency_hz"] != 20:
            raise ValueError("R1 controller configuration changed")
        if problem_info(str(bddl))["language_instruction"] != obs["language"]:
            raise ValueError("R1 task instruction changed")
        settings = None
        if obs["variant"]:
            with closing(create(bddl_file_name=str(bddl.with_name(obs["variant"]["name"] + ".bddl")),
                                **options)) as geometry:
                if geometry.language_instruction != obs["language"] or geometry.problem_name != problem_info(str(bddl))["problem_name"]:
                    raise ValueError("Shifted camera changes the task predicate")
                _, settings = camera_config(geometry.sim)
        random.seed(seed)
        np.random.seed(seed)
        with closing(create(bddl_file_name=str(bddl), **options)) as env:
            env.seed(seed)
            index, canonical = camera_config(env.sim)
            env.reset()
            # Pinned source/digest checked above, matching R1 loader.
            init_state = np.asarray(torch.load(initial, map_location="cpu", weights_only=False)[obs["trial"]])
            if array_hash(init_state) != source["selected_init_sha256"]:
                raise ValueError("R1 initial state changed")
            env.set_init_state(init_state)
            for _ in range(source["settling_steps"]):
                env.step(np.zeros(7))
            env.sim.forward()
            archived = load_arrays(replay, obs["data"])
            expected = {k: v for k, v in archived.items() if k.startswith("state_")}
            require_same_state(expected, snapshot(env), obs["state_id"], obs["camera_id"], "regeneration")
            controller = env.robots[0].controller
            frozen_controller = controller_state(controller)
            update_camera(env.sim, index, settings if settings is not None else canonical, mj_camlight)
            env._update_observables(force=True)
            lib = LiberoReplay(env, env.env._get_observations(), image, quat_axis)
            require_same_state(expected, snapshot(env), obs["state_id"], obs["camera_id"], "camera rendering")
            if (model_fingerprint(env.sim, index) != obs["model_sha256"]
                    or controller_state(controller) != frozen_controller
                    or not np.array_equal(env.sim.data.get_camera_xpos("agentview"), obs["camera"]["position_m"])
                    or not np.array_equal(env.sim.data.get_camera_xmat("agentview"), obs["camera"]["rotation_world_from_camera"])
                    or float(env.sim.model.cam_fovy[index]) != obs["camera"]["fovy_deg"]):
                raise ValueError("R1 model, controller or camera calibration mismatch")
            rgb, proprio = lib.observation()
            if not np.array_equal(rgb, archived["main_image_policy"]) or not np.array_equal(proprio, archived["proprio_policy"]):
                raise ValueError("Regenerated initial policy input differs from R1")
            yield lib, {
                "state_sha256": {key: array_hash(value) for key, value in expected.items()},
                "controller_sha256": hashlib.sha256(
                    json.dumps(frozen_controller, sort_keys=True).encode()
                ).hexdigest(),
                "rgb_sha256": array_hash(rgb), "predicate": "ControlEnv.check_success",
                "model_sha256": obs["model_sha256"], "simulator": dataset["simulator"],
            }
    return open_case
