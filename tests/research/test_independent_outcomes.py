import unittest

from scripts.research.experiments.independent import CANDIDATES, choose_candidates, engineering_ids
from scripts.research.metrics.outcomes import outcomes


class IndependentTests(unittest.TestCase):
    def test_candidates_are_fixed_and_require_effective_zero_alpha(self):
        rows = [{"group": key, "alpha": 0, "effective_changed": 1} for key in reversed(CANDIDATES)]
        rows.append({"group": "unplanned", "alpha": 0, "effective_changed": 99})
        self.assertEqual([row["group"] for row in choose_candidates({"candidates": rows})], list(CANDIDATES))
        rows[0]["alpha"] = .5
        with self.assertRaisesRegex(ValueError, "Gate C did not seal"):
            choose_candidates({"candidates": rows})

    def test_engineering_selects_only_the_first_preregistered_state(self):
        cases = {f"{state}-{view}-{cond}": {"observation": {"state_id": state}}
                 for state in ("a", "b") for view in ("id", "ood") for cond in range(6)}
        self.assertEqual(engineering_ids(cases), {key for key in cases if key.startswith("a-")})

    def test_independent_uncertainty_preserves_state_and_task_pairing(self):
        records = []
        for task in range(2):
            for trial in range(2):
                for side in ("id", "ood"):
                    for label in ("grpo", "edit"):
                        records.append({"steps": 1, "success": side == "id" or label == "edit" and task == 0, "case": {
                            "pair_id": f"{task}/{trial}", "view": side, "pair_severity": 3,
                            "subset": "new_states", "condition": {"label": label},
                            "observation": {"task": {"suite": "object", "original_id": task, "name": f"task{task}"}},
                        }})
        first = outcomes(records)
        self.assertEqual(first, outcomes(records[::-1]))
        result = first["edit"]["task_cluster_paired"]
        self.assertEqual((result["tasks"], result["states"], result["shifted_delta"], result["camera_gap_delta"]),
                         (2, 4, .5, -.5))
        self.assertEqual(first["edit"]["strata"]["new_states/ood"]["gained"], 2)
