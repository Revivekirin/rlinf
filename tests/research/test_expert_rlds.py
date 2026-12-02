"""CPU gates for source-bound timing and protocol-specific split isolation."""

import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.research.data.expert_rlds import (SOURCE_REVISION, audit_and_split,
                                               SUITES, balanced_source_order,
                                               provisional_baseline_manifest, sha_stats,
                                               iter_provisional_baseline_samples,
                                               verify_provisional_baseline_manifest,
                                               verify_source_inventory)


class ExpertRLDSGatesTest(unittest.TestCase):
    def test_provisional_manifest_is_hash_bound_and_cannot_enter_strict_gate(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "outputs/dataset_analysis/trajectory_data"
            archive.mkdir(parents=True)
            evidence = {}
            for claim in ("reference_source_code", "nine_episode_lag_diagnostic"):
                path = root / f"{claim}.txt"
                path.write_text(claim)
                evidence[claim] = path
            for suite, dataset_name in SUITES.items():
                shard_root = root / "data/data/modified_libero_rlds" / dataset_name / "1.0.0"
                shard_root.mkdir(parents=True)
                shard = shard_root / "train/part.tfrecord"
                shard.parent.mkdir()
                shard.write_bytes(suite.encode())
                audit = {"status": "AUDITED", "synthetic": False, "dataset_name": dataset_name,
                         "source": {"revision": SOURCE_REVISION, "source_files_sha256": "a" * 64,
                                    "files": {"train/part.tfrecord": {"bytes": shard.stat().st_size,
                                                                       "sha256": hashlib.sha256(shard.read_bytes()).hexdigest()}}},
                         "episodes": [{"episode_id": f"{suite}-0", "task": "task", "steps": 10,
                                       "sha256": "b" * 64, "source_file_path": str(shard)}]}
                (archive / f"{suite}.json").write_text(json.dumps(audit))
            stats = {"q01": [0] * 7, "q99": [1] * 7, "mask": [True] * 6 + [False]}
            manifest = provisional_baseline_manifest(root, evidence, stats_sha256=sha_stats(stats),
                                                     count=12, seed=3101)
            path = root / "provisional.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(verify_provisional_baseline_manifest(path, stats), manifest)
            self.assertEqual(manifest["status"], "PROVISIONAL")
            self.assertEqual(manifest["timing_status"], "INFERRED")
            calls = []
            def selected_reader(_root, suite, _stats, _timing, _split, *, positions, provisional_rows):
                calls.append((suite, set(provisional_rows)))
                for episode_id, indices in positions.items():
                    for index in indices:
                        yield {"suite": suite, "episode_id": episode_id, "timestep": index}
            with patch("scripts.research.data.expert_rlds.iter_nominal_samples", selected_reader):
                samples = list(iter_provisional_baseline_samples(path, stats, limit=1))
            self.assertEqual(len(samples), 1)
            self.assertEqual(len(calls), 1)
            self.assertEqual(samples[0], manifest["sample_order"][0])
            with self.assertRaisesRegex(ValueError, "action statistics"):
                verify_provisional_baseline_manifest(path, {**stats, "q01": [1] * 7})
            with self.assertRaisesRegex(ValueError, "timing evidence"):
                audit_and_split(root, "goal", path, path)
            shard = root / "data/data/modified_libero_rlds" / SUITES["goal"] / "1.0.0/train/part.tfrecord"
            shard.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "differs from the audit"):
                verify_provisional_baseline_manifest(path, stats)

    def test_balanced_source_order_is_deterministic_and_episode_balanced(self):
        rows = [{"suite": suite, "task": "task", "episode_id": f"{suite}-{episode}", "steps": 8}
                for suite in ("goal", "spatial", "long") for episode in range(2)]
        order = balanced_source_order(rows, 24, 3101)
        self.assertEqual(order, balanced_source_order(list(reversed(rows)), 24, 3101))
        self.assertEqual(len({(row["suite"], row["episode_id"], row["timestep"]) for row in order}), 24)
        for suite in ("goal", "spatial", "long"):
            self.assertEqual(sum(row["suite"] == suite for row in order), 8)
            for episode in range(2):
                self.assertEqual(sum(row["episode_id"] == f"{suite}-{episode}" for row in order), 4)
        with self.assertRaisesRegex(ValueError, "Not enough unique"):
            balanced_source_order(rows, 49, 3101)

    def test_requires_timing_provenance_and_task_disjoint_split(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "outputs/dataset_analysis/trajectory_data"
            archive.mkdir(parents=True)
            audit = {"status": "AUDITED", "synthetic": False,
                     "dataset_name": "libero_goal_no_noops",
                     "source": {"revision": SOURCE_REVISION, "source_files_sha256": "source-digest"},
                     "episodes": [
                         {"episode_id": "train", "task": "task-a"},
                         {"episode_id": "test", "task": "task-b"},
                     ]}
            (archive / "goal.json").write_text(json.dumps(audit))
            timing = root / "timing.json"
            split = root / "split.json"
            evidence_file = root / "source.py"
            evidence_file.write_text("# recorded producer evidence\n")
            evidence_sha = hashlib.sha256(evidence_file.read_bytes()).hexdigest()
            timing.write_text(json.dumps({"status": "INFERRED", "alignment": "pre_action",
                                          "source_revision": SOURCE_REVISION,
                                          "source_files_sha256": "source-digest",
                                          "dataset_name": "libero_goal_no_noops",
                                          "evidence": [
                                              {"claim": claim, "path": str(evidence_file),
                                               "sha256": evidence_sha, "explanation": "audited source"}
                                              for claim in ("producer_identity", "image_action_alignment",
                                                            "state_action_alignment")]}))
            split.write_text(json.dumps({"schema": 1, "dataset_name": "libero_goal_no_noops",
                                         "source_files_sha256": "source-digest",
                                         "train_episode_ids": ["train"], "heldout_episode_ids": ["test"]}))
            with self.assertRaisesRegex(ValueError, "timing evidence"):
                audit_and_split(root, "goal", timing, split)
            evidence = json.loads(timing.read_text())
            evidence["status"] = "VERIFIED"
            timing.write_text(json.dumps(evidence))
            _, _, selected = audit_and_split(root, "goal", timing, split)
            self.assertEqual(selected, {"train"})
            audit["episodes"][1]["task"] = "task-a"
            (archive / "goal.json").write_text(json.dumps(audit))
            with self.assertRaisesRegex(ValueError, "Original tasks overlap"):
                audit_and_split(root, "goal", timing, split)

    def test_source_inventory_detects_changed_shard(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "data/data/modified_libero_rlds/libero_goal_no_noops/1.0.0"
            source.mkdir(parents=True)
            shard = source / "sample.tfrecord"
            shard.write_bytes(b"original")
            audit = {"source": {"files": {shard.name: {
                "bytes": 8, "sha256": hashlib.sha256(b"original").hexdigest(),
            }}}}
            self.assertEqual(verify_source_inventory(root, "goal", audit), source)
            shard.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "differs from the audit"):
                verify_source_inventory(root, "goal", audit)

    def test_protocol_split_allows_seen_tasks_but_rejects_state_and_camera_leakage(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "outputs/dataset_analysis/trajectory_data"
            archive.mkdir(parents=True)
            audit = {"status": "AUDITED", "synthetic": False,
                     "dataset_name": "libero_goal_no_noops",
                     "source": {"revision": SOURCE_REVISION, "source_files_sha256": "digest"},
                     "episodes": [{"episode_id": "a", "task": "task-1", "steps": 1},
                                  {"episode_id": "b", "task": "task-1", "steps": 1}]}
            (archive / "goal.json").write_text(json.dumps(audit))
            evidence_file = root / "evidence.py"
            evidence_file.write_text("fixture")
            timing_path = root / "timing.json"
            timing_path.write_text(json.dumps({
                "status": "VERIFIED", "alignment": "pre_action",
                "source_revision": SOURCE_REVISION, "source_files_sha256": "digest",
                "dataset_name": "libero_goal_no_noops",
                "evidence": [{"claim": claim, "path": str(evidence_file),
                              "sha256": hashlib.sha256(b"fixture").hexdigest(),
                              "explanation": "test fixture"}
                             for claim in ("producer_identity", "image_action_alignment",
                                           "state_action_alignment")]}))
            split_path = root / "split.json"
            split = {"schema": 2, "dataset_name": "libero_goal_no_noops",
                     "source_files_sha256": "digest", "protocol": "seen_task_unseen_state",
                     "train_episode_ids": ["a"], "heldout_episode_ids": ["b"],
                     "episode_groups": {
                         "a": {"trajectory_id": "traj-a", "physical_state_ids": ["state-a"],
                               "camera_ids": ["nominal"]},
                         "b": {"trajectory_id": "traj-b", "physical_state_ids": ["state-b"],
                               "camera_ids": ["nominal"]}}}
            def check():
                split_path.write_text(json.dumps(split))
                return audit_and_split(root, "goal", timing_path, split_path)
            self.assertEqual(check()[2], {"a"})
            split["episode_groups"]["b"]["physical_state_ids"] = ["state-a"]
            with self.assertRaisesRegex(ValueError, "physical state leaks"):
                check()
            split["episode_groups"]["b"]["physical_state_ids"] = ["state-b"]
            split["protocol"] = "seen_task_unseen_camera"
            with self.assertRaisesRegex(ValueError, "shares a camera"):
                check()
            split["episode_groups"]["b"]["camera_ids"] = ["plus-1"]
            self.assertEqual(check()[2], {"a"})
            split["protocol"] = "unseen_task_unseen_camera"
            with self.assertRaisesRegex(ValueError, "Original tasks overlap"):
                check()
            audit["episodes"][1]["task"] = "task-2"
            (archive / "goal.json").write_text(json.dumps(audit))
            self.assertEqual(check()[2], {"a"})
            split["episode_groups"]["b"]["trajectory_id"] = "traj-a"
            with self.assertRaisesRegex(ValueError, "Trajectory or physical state leaks"):
                check()


if __name__ == "__main__":
    unittest.main()
