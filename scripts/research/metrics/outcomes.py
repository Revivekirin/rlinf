"""Outcome summaries using paired cases and explicit denominators."""

from collections import defaultdict

def paired_m2_arms(frozen, adapted):
    """Compare two complete M2 arm records on identical sealed case identities."""
    def index(records):
        result = {}
        for row in records:
            case = row["case"]
            key = (case["pair_id"], case["view"], case["seed"], case["horizon"],
                   case["observation"]["observation_id"])
            if key in result or row.get("status") != "PASS" or type(row.get("success")) is not bool:
                raise ValueError("Incomplete or repeated M2 outcome")
            result[key] = row
        return result
    left, right = index(frozen), index(adapted)
    if not left or left.keys() != right.keys():
        raise ValueError("M2 arms do not cover identical cases")
    if any(left[key]["case"] != right[key]["case"] for key in left):
        raise ValueError("M2 arms differ in sealed case geometry or task identity")
    summary = {}
    for view in ("id", "ood"):
        keys = [key for key in left if key[1] == view]
        if not keys:
            raise ValueError("Both nominal and Camera cases are required")
        pairs = [(left[key]["success"], right[key]["success"]) for key in keys]
        summary[view] = {"n": len(keys), "frozen_success": sum(a for a, _ in pairs),
                         "adapted_success": sum(b for _, b in pairs),
                         "gained": sum(not a and b for a, b in pairs),
                         "lost": sum(a and not b for a, b in pairs),
                         "both_success": sum(a and b for a, b in pairs),
                         "both_fail": sum(not a and not b for a, b in pairs)}
    return summary


def outcomes(records):
    import numpy as np
    by_label = defaultdict(dict)
    for row in records:
        case = row["case"]
        by_label[case["condition"]["label"]][(case["pair_id"], case["view"])] = row
    grpo = by_label.get("grpo", {})
    result = {}
    for label, episodes in sorted(by_label.items()):
        strata = defaultdict(list)
        for key, row in episodes.items():
            case = row["case"]
            task = case["observation"]["task"]["suite"]
            severity = case["pair_severity"]
            groups = [("all", case["view"]), (task, case["view"]),
                      (f"severity:{severity}", case["view"])]
            if "subset" in case:
                groups.extend(((case["subset"], case["view"]),
                               (case["observation"]["task"]["name"], case["view"])))
            for name in groups:
                strata[name].append((key, row))
        entries = {}
        for (stratum, view), subset in sorted(strata.items()):
            compared = [(r["success"], grpo[key]["success"]) for key, r in subset if key in grpo]
            counts = {
                "gained": sum(a and not b for a, b in compared),
                "lost": sum(b and not a for a, b in compared),
                "both_success": sum(a and b for a, b in compared),
                "both_fail": sum(not a and not b for a, b in compared),
            }
            entries[f"{stratum}/{view}"] = dict(
                n=len(subset), successes=sum(r["success"] for _, r in subset),
                success_rate=sum(r["success"] for _, r in subset) / len(subset),
                mean_steps=sum(r["steps"] for _, r in subset) / len(subset),
                grpo_pairs=len(compared), delta_vs_grpo=(counts["gained"] - counts["lost"]) / len(compared)
                if compared else None, **counts,
            )
        canonical, shifted = entries.get("all/id"), entries.get("all/ood")
        result[label] = {"strata": entries,
                         "canonical_minus_shifted": canonical["success_rate"] - shifted["success_rate"]
                         if canonical and shifted else None}
        if any("subset" in row["case"] for row in episodes.values()):
            clusters = defaultdict(list)
            for pair, view in episodes:
                if view != "id" or any(key not in episodes or key not in grpo
                                       for key in ((pair, "id"), (pair, "ood"))):
                    continue
                task = episodes[pair, view]["case"]["observation"]["task"]
                delta = [int(episodes[pair, side]["success"]) - int(grpo[pair, side]["success"])
                         for side in ("id", "ood")]
                clusters[(task["suite"], task["name"])].append([*delta, delta[0] - delta[1]])
            if clusters:
                values = np.asarray([np.mean(items, axis=0) for _, items in sorted(clusters.items())])
                point = values.mean(axis=0)
                result[label]["task_cluster_paired"] = {
                    "tasks": len(values), "states": sum(map(len, clusters.values())),
                    **dict(zip(("canonical_delta", "shifted_delta", "camera_gap_delta"), point.tolist())),
                }
                if len(values) > 1:
                    # Resample entire original tasks, retaining their states and paired views.
                    indexes = np.random.default_rng(3101).integers(0, len(values), (2000, len(values)))
                    ci = np.quantile(values[indexes].mean(axis=1), (0.025, 0.975), axis=0)
                    result[label]["task_cluster_paired"]["descriptive_95pct_interval"] = ci.T.tolist()
    return result
