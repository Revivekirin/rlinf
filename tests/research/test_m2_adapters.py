"""Lightweight CPU fixtures for M2 low-rank and one-shot contracts."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

from scripts.research.data.expert_rlds import audit_one_shot_manifest, iter_one_shot_samples, sha_stats
from scripts.research.metrics.outcomes import paired_m2_arms


class M2CrossArmOutcomesTest(unittest.TestCase):
    def test_paired_gained_lost_requires_identical_cases(self):
        def row(pair, view, success):
            return {"status": "PASS", "success": success,
                    "case": {"pair_id": pair, "view": view, "seed": 3101, "horizon": 520,
                             "observation": {"observation_id": f"{pair}-{view}"}}}
        frozen = [row("a", "id", True), row("a", "ood", False)]
        adapted = [row("a", "id", False), row("a", "ood", True)]
        result = paired_m2_arms(frozen, adapted)
        self.assertEqual((result["id"]["lost"], result["ood"]["gained"]), (1, 1))
        with self.assertRaisesRegex(ValueError, "identical cases"):
            paired_m2_arms(frozen, adapted[:1])
        altered = [dict(item, case=dict(item["case"])) for item in adapted]
        altered[0]["case"]["camera_geometry"] = "changed"
        with self.assertRaisesRegex(ValueError, "sealed case geometry"):
            paired_m2_arms(frozen, altered)

try:
    import torch
    from torch import nn
except ImportError:
    torch = nn = None

if torch is not None:
    from scripts.research.models.fla import AttachedFLA, frozen_target_names, trainable_parameters
    from scripts.research.models.ftm import FeatureTokenModulation
    from scripts.research.models.ftm_checkpoint import (load_adapter, load_fla_adapter,
                                                        save_adapter, save_fla_adapter)
    from scripts.research.models.ftm_integration import (_observation, _same_prediction,
                                                          _same_state_dict, _training_targets)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@unittest.skipUnless(torch is not None, "PyTorch is unavailable in local CPU environment")
class FTMIntegrationContractsTest(unittest.TestCase):
    def test_adapter_state_comparison_checks_keys_and_values(self):
        state = {"gamma": torch.zeros(2176), "beta": torch.ones(2176)}
        self.assertTrue(_same_state_dict(state, {name: value.clone() for name, value in state.items()}))
        self.assertFalse(_same_state_dict(state, {"gamma": state["gamma"]}))
        changed = {name: value.clone() for name, value in state.items()}
        changed["beta"][0] = 2
        self.assertFalse(_same_state_dict(state, changed))

    def test_probe_uses_native_raw_rgb_shape(self):
        observation = _observation()
        self.assertEqual(tuple(observation["main_images"].shape), (1, 256, 256, 3))
        self.assertEqual(observation["main_images"].dtype, torch.uint8)
        self.assertEqual(tuple(observation["states"].shape), (1, 8))

    def test_probe_checkpoint_is_explicitly_synthetic_and_round_trips(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp) / "adapter"
            module = FeatureTokenModulation()
            checkpoint = {"repo_id": "fixture/grpo", "revision": "fixture-1",
                          "path": str(Path(temp) / "base"), "config_sha256": "config",
                          "dataset_statistics_sha256": "statistics"}
            stats = {"q01": [-1] * 7, "q99": [1] * 7,
                     "mask": [True] * 6 + [False]}
            with self.assertRaises(ValueError):
                save_adapter(directory, module, checkpoint=checkpoint,
                             dataset={"protocol": "integration_probe", "input": "real_data"},
                             stats=stats, training={"updates": 0})
            self.assertFalse(directory.exists())
            saved = save_adapter(directory, module, checkpoint=checkpoint,
                                 dataset={"protocol": "integration_probe",
                                          "input": "synthetic_zero_rgb"},
                                 stats=stats, training={"updates": 0})
            loaded, metadata = load_adapter(directory, expected_checkpoint=checkpoint)
            self.assertEqual(saved, metadata)
            self.assertEqual(metadata["dataset"]["protocol"], "integration_probe")
            self.assertTrue(torch.equal(module.gamma, loaded.gamma))
            self.assertTrue(torch.equal(module.beta, loaded.beta))

    def test_prediction_comparison_checks_actions_and_tokens(self):
        prediction = (torch.zeros(1, 8, 7),
                      {"forward_inputs": {"action_tokens": torch.full((1, 8, 7), 31744)}})
        self.assertTrue(_same_prediction(prediction, prediction))
        changed = (torch.zeros(1, 8, 7),
                   {"forward_inputs": {"action_tokens": torch.full((1, 8, 7), 31745)}})
        self.assertFalse(_same_prediction(prediction, changed))

    def test_inference_tokens_become_regular_ce_targets(self):
        with torch.inference_mode():
            tokens = torch.full((1, 8, 7), 31744, dtype=torch.long)
        target = _training_targets(tokens, torch.device('cpu'))
        self.assertFalse(target.is_inference())
        logits = torch.zeros(1, 56, 256, requires_grad=True)
        valid = torch.zeros(1, 56, dtype=torch.bool)
        valid[:, :7] = True
        from scripts.research.metrics.supervised_action import masked_action_cross_entropy
        masked_action_cross_entropy(logits, target, valid).backward()
        self.assertIsNotNone(logits.grad)


class M2ManifestTests(unittest.TestCase):
    def test_development_manifest_internal_contract(self):
        root = Path(__file__).resolve().parents[2]
        manifest = json.loads((root / "configs/research/m2_dev_gateb_grpo_v1.json").read_text())
        self.assertEqual(manifest["protocol"], "development_diagnostic")
        self.assertIn("never final evaluation", manifest["exposure"])
        self.assertEqual(len(manifest["cases"]), 2)
        self.assertEqual({case["view"] for case in manifest["cases"].values()}, {"id", "ood"})
        for key, case in manifest["cases"].items():
            self.assertEqual(hashlib.sha256(json.dumps(case, sort_keys=True, allow_nan=False).encode()).hexdigest(), key)
            self.assertIn("camera", case["observation"])
            self.assertEqual(case["horizon"], 32)

    def test_development_cases_match_available_r1_r2b_evidence(self):
        root = Path(__file__).resolve().parents[2]
        manifest = json.loads((root / "configs/research/m2_dev_gateb_grpo_v1.json").read_text())
        source_path = root / manifest["case_source_manifest"]
        if not source_path.is_file():
            self.skipTest(f"R2B source evidence unavailable: {source_path}")
        self.assertEqual(digest(source_path), manifest["case_source_manifest_sha256"])
        source = json.loads(source_path.read_text())
        r1 = root / "outputs/research/R1" / source["r1"]
        if not (r1 / "dataset.json").is_file() or not (r1 / "status.json").is_file():
            self.skipTest(f"R1 source evidence unavailable: {r1}")
        self.assertEqual(digest(r1 / "dataset.json"), manifest["r1_dataset_sha256"])
        self.assertEqual(digest(r1 / "status.json"), manifest["r1_status_sha256"])
        self.assertEqual(manifest["checkpoint"], source["selection"]["checkpoints"]["grpo"])
        for key, case in manifest["cases"].items():
            self.assertIn(case, source["cases"].values())


@unittest.skipIf(np is None, "NumPy unavailable in local CPU environment")
class OneShotContractTests(unittest.TestCase):
    def test_pre_action_expert_chunks_and_terminal_mask(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.txt"
            source.write_text("fixture: pre-action producer, expert and camera audit")
            stats = {"q01": [-1] * 7, "q99": [1] * 7, "mask": [True] * 6 + [False]}
            episodes = []
            for name, partition, camera in (("train", "train", "cam-a"), ("test", "test", "cam-b")):
                file = root / f"{name}.npz"
                np.savez(file, rgb=np.zeros((2, 256, 256, 3), dtype=np.uint8),
                         actions=np.zeros((2, 7), dtype=np.float32),
                         state=np.zeros((2, 8), dtype=np.float32))
                episodes.append({"episode_id": name, "demo_id": name, "original_task": "task-1",
                                 "suite": "goal", "language": "pick object", "camera_id": camera,
                                 "camera_geometry": {"position_m": [0 if camera == "cam-a" else 1, 0, 1],
                                                     "rotation_world_from_camera": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                                                     "fovy_deg": 45},
                                 "physical_state_ids": [f"{name}-{i}" for i in range(2)],
                                 "partition": partition, "file": str(file), "sha256": digest(file), "length": 2})
            manifest = {"schema": 1, "protocol": "one_shot_camera", "status": "VERIFIED",
                        "dataset_revision": "fixture-r1",
                        "source_checkpoint": {"repo_id": "fixture-policy", "revision": "r1"},
                        "alignment": "pre_action",
                        "action_stats_sha256": sha_stats(stats), "evaluation_camera_protocol": "unseen_camera",
                        "episodes": episodes, "evidence": [
                            {"path": str(source), "sha256": digest(source), "claim": claim,
                             "explanation": "synthetic fixture"}
                            for claim in ("expert_identity", "pre_action_alignment", "camera_render_alignment")]}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(len(list(iter_one_shot_samples(path, stats))), 2)
            final = list(iter_one_shot_samples(path, stats))[-1]
            self.assertEqual(sum(final["valid_positions"]), 7)
            manifest["episodes"][1]["physical_state_ids"][0] = "train-0"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "leaks"):
                audit_one_shot_manifest(path, stats_sha256=sha_stats(stats))


@unittest.skipIf(torch is None, "PyTorch unavailable in local CPU environment")
class FLATests(unittest.TestCase):
    def test_frozen_siglip_target_manifest_matches_r0_inventory(self):
        root = Path(__file__).resolve().parents[2]
        path = root / "configs/research/m2_fla_siglip_mlp_r16.json"
        names = frozen_target_names(root, path, rank=16)
        self.assertEqual(len(names), 54)
        with TemporaryDirectory() as temp:
            altered = json.loads(path.read_text())
            altered["targets"][0]["weight_shape"] = [4303, 1152]
            changed = Path(temp) / "targets.json"
            changed.write_text(json.dumps(altered))
            with self.assertRaises(ValueError):
                frozen_target_names(root, changed, rank=16)

    def test_identity_gradients_scoped_cleanup_and_checkpoint(self):
        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.vision_backbone = nn.Module()
                self.vision_backbone.fused_featurizer = nn.Linear(3, 4, bias=False)
                self.head = nn.Linear(4, 1, bias=False)

            def forward(self, x):
                return self.head(self.vision_backbone.fused_featurizer(x))

        model = Policy()
        target = "vision_backbone.fused_featurizer.blocks.0.mlp.fc1"
        inventory = {target: model.vision_backbone.fused_featurizer}
        x = torch.randn(2, 3)
        before = model(x).detach().clone()
        base = {name: value.detach().clone() for name, value in model.state_dict().items()}
        with patch("scripts.research.models.fla.siglip_mlp_targets", return_value=inventory):
            with AttachedFLA(model, rank=2) as attached:
                self.assertTrue(torch.equal(model(x), before))
                params = trainable_parameters(model)
                self.assertEqual(len(params), 2)
                model(x).sum().backward()
                self.assertIsNotNone(attached.module.update(target).B.grad)
                self.assertGreater(float(attached.module.update(target).B.grad.abs().sum()), 0)
                self.assertTrue(all(p.grad is None for p in model.head.parameters()))
                with TemporaryDirectory() as temp:
                    checkpoint = {"repo_id": "fixture", "revision": "r1", "config_sha256": "c",
                                  "dataset_statistics_sha256": "s"}
                    save_fla_adapter(Path(temp) / "fla", attached.module, checkpoint=checkpoint,
                                     dataset={"protocol": "source_only", "manifest_sha256": "m"},
                                     stats={}, training={"updates": 0})
                    restored, _ = load_fla_adapter(Path(temp) / "fla", model,
                                                   expected_checkpoint=checkpoint)
                    self.assertEqual(set(restored.state_dict()), set(attached.module.state_dict()))
                    for name in restored.state_dict():
                        self.assertTrue(torch.equal(restored.state_dict()[name], attached.module.state_dict()[name]))
            self.assertFalse(hasattr(model, "fla"))
            self.assertTrue(torch.equal(model(x), before))
            for name, value in base.items():
                self.assertTrue(torch.equal(model.state_dict()[name], value))

    @unittest.skipIf(np is None, "NumPy unavailable in local CPU environment")
    def test_closed_loop_adapter_scope_and_native_action_preparation(self):
        from scripts.research.experiments.closed_loop import rollout_with_adapter

        class Environment:
            steps = 0

            def observation(self):
                return np.zeros((256, 256, 3), dtype=np.uint8), np.zeros(8)

            def state(self):
                return np.asarray([self.steps], dtype=np.float32)

            def advance(self, action):
                self.steps += 1

            def success(self):
                return self.steps == 1

        class Policy:
            active = False

            @contextmanager
            def attach_adapter(self, directory, *, expected_checkpoint):
                self.active = True
                try:
                    yield self
                finally:
                    self.active = False

            def predict(self, observations):
                assert self.active
                assert observations["task_descriptions"] == ["task"]
                return (torch.zeros(1, 8, 7),
                        {"forward_inputs": {"action_tokens": torch.full((1, 8, 7), 31744)}})

        action_utils = types.ModuleType("rlinf.envs.action_utils")
        prepared_inputs = []

        def prepare_actions(actions, kind):
            self.assertIsInstance(actions, np.ndarray)
            self.assertEqual(actions.shape, (1, 8, 7))
            self.assertEqual(kind, "openvla_oft")
            prepared_inputs.append(actions.copy())
            return actions.copy()

        action_utils.prepare_actions_for_libero = prepare_actions
        rlinf = types.ModuleType("rlinf")
        envs = types.ModuleType("rlinf.envs")
        with patch.dict(sys.modules, {"rlinf": rlinf, "rlinf.envs": envs,
                                      "rlinf.envs.action_utils": action_utils}):
            policy = Policy()
            trajectory, result = rollout_with_adapter(Environment(), policy, "task", 1,
                                                      adapter_directory="fixture", checkpoint={"repo_id": "fixture"})
        self.assertFalse(policy.active)
        self.assertEqual(result["steps"], 1)
        self.assertEqual(trajectory["tokens"].shape, (1, 8, 7))
        self.assertEqual(len(prepared_inputs), 1)

    @unittest.skipIf(np is None, "NumPy unavailable in local CPU environment")
    def test_m2_episode_batch_resume_and_immutable_manifest(self):
        from scripts.research.experiments.closed_loop import run_m2_adapter_episodes
        from scripts.research.experiments.module_rollback import hash_object

        case = {"seed": 1, "horizon": 1, "pair_id": "pair", "view": "ood",
                "pair_severity": "camera", "condition": {"label": "grpo"},
                "observation": {"language": "task", "task": {"suite": "goal"}}}
        manifest = {"schema": 1, "role": "grpo", "checkpoint": {"repo_id": "fixture"},
                    "adapter_directory": None, "cases": {hash_object(case): case}}

        @contextmanager
        def open_case(_case):
            yield object(), {"aligned": True}

        trajectory = {"states": np.asarray([[0], [1]], dtype=np.float32),
                      "decoded": np.zeros((1, 8, 7), dtype=np.float32),
                      "tokens": np.full((1, 8, 7), 31744, dtype=np.int64),
                      "executed": np.zeros((1, 7), dtype=np.float32),
                      "success_checks": np.asarray([True])}
        result = {"steps": 1, "success": True, "reason": "success", "query_inputs": []}
        policy = type("Policy", (), {"model": nn.Linear(1, 1)})()
        with TemporaryDirectory() as temp:
            out = Path(temp) / "M2" / "run"
            with patch("scripts.research.experiments.closed_loop.rollout_with_adapter",
                       return_value=(trajectory, result)) as rollout:
                first = run_m2_adapter_episodes(out, manifest, open_case, policy, max_units=1)
                second = run_m2_adapter_episodes(out, manifest, open_case, policy, max_units=1)
            self.assertEqual(first["status"], "COMPLETE")
            self.assertEqual(second["episodes"], 1)
            self.assertEqual(rollout.call_count, 1)
            with self.assertRaisesRegex(ValueError, "changes the frozen manifest"):
                run_m2_adapter_episodes(out, dict(manifest, role="sft"), open_case, policy, max_units=1)
