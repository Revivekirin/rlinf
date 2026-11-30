import unittest

import numpy as np

from scripts.research.experiments.closed_loop import rollout
from scripts.research.experiments.outcome_selection import cases, select
from scripts.research.metrics.outcomes import outcomes


class Simulator:
    def __init__(self, success_step):
        self.steps = 0
        self.success_step = success_step

    def state(self):
        return np.array([self.steps], dtype=np.int64)

    def observation(self):
        return np.array([self.steps], dtype=np.uint8), self.state()

    def advance(self, action):
        self.steps += 1

    def success(self):
        return self.steps == self.success_step


def predict(rgb, state):
    return np.full((8, 7), state[0], dtype=float), np.full((8, 7), 31744, dtype=int)


class ClosedLoopTests(unittest.TestCase):
    def test_chunks_use_fresh_observations_and_stop_on_explicit_predicate(self):
        trajectory, record = rollout(Simulator(10), predict, lambda chunk: chunk + 1, 32)
        self.assertTrue(record["success"])
        self.assertEqual(record["steps"], 10)
        self.assertEqual(trajectory["executed"][:, 0].tolist(), [1] * 8 + [9] * 2)
        self.assertEqual(trajectory["success_checks"].tolist(), [False] * 9 + [True])
        self.assertNotEqual(*record["query_inputs"])

    def test_horizon_truncates_last_chunk(self):
        trajectory, record = rollout(Simulator(100), predict, lambda chunk: chunk, 11)
        self.assertEqual(record["reason"], "horizon")
        self.assertEqual(trajectory["executed"].shape, (11, 7))

    def test_selection_reproducible_and_low_response_is_effective(self):
        groups = [("dino", "vision.dinov2"), ("sig", "vision.siglip"), ("projector", "projector"),
                  ("layer.self_attn.q_proj", "transformer"), ("layer.mlp.up_proj", "transformer"),
                  ("lm.embed", "language_model"), ("lm_head", "action.logits"), ("lm.norm", "language_model")]
        rows = [dict(group=g, region=r, alpha=0, effective_changed=1, owner_forward_observed=True,
                     effective_relative_l2=0.1, pair_response_rms=0 if g == "lm.norm" else 1,
                     id_action_rms=0.25, ood_action_rms=0.5) for g, r in groups]
        leaves = {g: {"status": "READY"} for g, _ in groups}
        self.assertEqual(select(rows, leaves), select(rows[::-1], leaves))
        self.assertEqual(select(rows, leaves)[-1]["group"], "lm.norm")

    def test_case_protocol_and_paired_classification(self):
        obs, pairs = {}, []
        for suite in ("libero_goal", "libero_object", "libero_spatial"):
            a, b = f"{suite}-id", f"{suite}-ood"
            obs[a] = {"trial": 0, "task": {"suite": suite}}
            obs[b] = dict(obs[a], variant={"difficulty_level": 3})
            pairs.append({"pair_id": suite, "id": a, "ood": b})
        data = {"observations": obs, "pairs": pairs}
        config = {"diagnostic_trial": 0, "policy_seed": 1, "smoke_horizon": 32,
                  "diagnostic_horizon": 520, "alpha": 0.0}
        candidates = [{"group": f"group{i}"} for i in range(8)]
        plan = cases(data, candidates, "diagnostic", config)
        self.assertEqual(len(cases(data, candidates, "smoke", config)), 10)
        self.assertEqual(len(plan), 60)
        result = outcomes({"case": c, "success": c["condition"]["label"] == "group0", "steps": 1}
                          for c in plan.values())
        self.assertEqual(result["group0"]["strata"]["all/id"]["gained"], 3)
        self.assertEqual(result["group0"]["strata"]["all/ood"]["grpo_pairs"], 3)

    def test_offline_manifest_seal_and_empty_resume(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from scripts.common.integrity import sha
        from scripts.research.core.artifacts import write_json
        from scripts.research.experiments.closed_loop import validate_closed_loop

        with TemporaryDirectory() as temp:
            root = Path(temp)
            replay, run = root / "r1", root / "r2b"
            replay.mkdir()
            run.mkdir()
            (run / "episodes").mkdir()
            write_json(replay / "status.json", {"status": "PASS"})
            observed, pairs = {}, []
            for suite in ("libero_goal", "libero_object", "libero_spatial"):
                left, right = suite + "-id", suite + "-ood"
                observed[left] = {"trial": 0, "task": {"suite": suite}}
                observed[right] = dict(observed[left], variant={"difficulty_level": 2})
                pairs.append({"pair_id": suite, "id": left, "ood": right})
            dataset = {"observations": observed, "pairs": pairs}
            write_json(replay / "dataset.json", dataset)
            write_json(replay / "captures.json", {"policies": {}})
            config = {"diagnostic_trial": 0, "policy_seed": 1, "smoke_horizon": 32, "alpha": 0.0}
            candidates = [{"group": "layer"}]
            manifest = run / "manifest.json"
            write_json(manifest, {"schema": 1, "phase": "smoke", "r1_status_sha256": sha(replay / "status.json"),
                                  "selection": {"candidates": candidates}, "config": config,
                                  "cases": cases(dataset, candidates, "smoke", config)})
            write_json(run / "manifest-seal.json", {"sha256": sha(manifest)})
            self.assertEqual(validate_closed_loop(run, replay)["episodes"], 0)
            self.assertEqual(validate_closed_loop(run, replay)["status"], "PARTIAL")
            with manifest.open("a") as stream:
                stream.write(" ")
            with self.assertRaisesRegex(ValueError, "does not match"):
                validate_closed_loop(run, replay)

    def test_original_cli_default_still_dispatches_open_loop(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from scripts.research.cli import intervene

        with TemporaryDirectory() as directory:
            argv = ["intervene", "--r1", directory, "--run-id", "abc", "--mode", "coarse", "--preflight"]
            with patch("sys.argv", argv), patch.object(intervene, "ROOT", Path(directory).resolve()), patch.object(
                intervene, "execute", return_value={"status": "PREFLIGHT"},
            ) as execute:
                self.assertEqual(intervene.main(), 0)
            self.assertEqual(execute.call_args.args[3], "coarse")
            self.assertTrue((Path(directory) / "outputs/research/R2A/abc/attempts").is_dir())
