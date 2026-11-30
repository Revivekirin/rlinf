"""Outcome summaries using paired cases and explicit denominators."""

from collections import defaultdict


def outcomes(records):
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
            for name in (("all", case["view"]), (task, case["view"]),
                         (f"severity:{severity}", case["view"])):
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
    return result
