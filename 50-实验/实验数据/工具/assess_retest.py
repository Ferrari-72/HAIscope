"""Apply operator-supplied adoption criteria to verified retest scores."""


def validate_criteria(criteria):
    fields = {"target_metric", "min_target_repairs_per_agent", "min_protection_pairs_per_stratum_per_agent",
              "max_label_regressions_per_agent", "max_reason_regressions_per_agent"}
    shared_field = "min_shared_target_label_repairs"
    if not isinstance(criteria, dict) or not fields <= criteria.keys() <= (fields | {shared_field}):
        raise ValueError("Adoption criteria must supply the five required fields")
    metric = criteria["target_metric"]
    repairs = criteria["min_target_repairs_per_agent"]
    protection = criteria["min_protection_pairs_per_stratum_per_agent"]
    label_limit, reason_limit = (criteria[f"max_{kind}_regressions_per_agent"] for kind in ("label", "reason"))
    if (metric not in ("label", "reason") or any(type(value) is not int or value < 1 for value in (repairs, protection))
            or type(label_limit) is not int or label_limit < 0
            or (reason_limit is not None and (type(reason_limit) is not int or reason_limit < 0))):
        raise ValueError("Invalid target metric, coverage minima or regression limits")
    if shared_field in criteria and (type(criteria[shared_field]) is not int or criteria[shared_field] < 1):
        raise ValueError("min_shared_target_label_repairs must be a positive integer")
    return metric, repairs, protection, label_limit, reason_limit


def assess_retest(score, criteria):
    metric, repairs, protection, label_limit, reason_limit = validate_criteria(criteria)

    agents = {}
    for name, labels in score["agents"].items():
        strata = labels["by_stratum"]
        reasons = score.get("reason_review", {}).get("agents", {}).get(name, {})
        label_regressions = sum(len(group["regressed_ids"]) for group in strata.values())
        reason_regressions = sum(len(group["regressed_ids"]) for group in reasons.values()) if reasons else None
        old_correct_pairs = {key: len(strata[key]["preserve_opportunity_ids"]) - len(strata[key]["preserve_unavailable_ids"])
                             for key in ("neighbor", "preserve")}
        target = strata["target"] if metric == "label" else reasons.get("target", {})
        target_repairs = len(target.get("repaired_ids", []))
        exceeded, gaps = [], []
        if label_regressions > label_limit:
            exceeded.append("label_regression_limit_exceeded")
        if reason_limit is not None and reason_regressions is not None and reason_regressions > reason_limit:
            exceeded.append("reason_regression_limit_exceeded")
        if target_repairs < repairs:
            gaps.append("target_repair_minimum_unmet")
        for stratum, count in old_correct_pairs.items():
            if count < protection:
                gaps.append(f"{stratum}_coverage_minimum_unmet")
        if reason_limit is not None and (not reasons or any(
                group[key] for group in reasons.values() for key in ("unreviewed_ids", "unresolved_ids", "unavailable_ids"))):
            gaps.append("reason_regression_coverage_incomplete")
        agents[name] = {"target_repairs": target_repairs, "complete_old_correct_pairs": old_correct_pairs,
                        "label_regressions": label_regressions, "reason_regressions": reason_regressions,
                        "exceeded_limits": exceeded, "unmet_requirements": gaps}
    shared_check, shared_gaps = {}, []
    if "min_shared_target_label_repairs" in criteria:
        shared = score["cross_agent"]["reference_alignment_by_stratum"]["target"]["fixed_to_all_match_ids"]
        if len(shared) < criteria["min_shared_target_label_repairs"]:
            shared_gaps.append("shared_target_label_repair_minimum_unmet")
        shared_check = {"shared_target_label_repair_ids": shared, "unmet_requirements": shared_gaps}
    if any(row["exceeded_limits"] for row in agents.values()):
        status = "reconsider_revision"
    elif shared_gaps or any(row["unmet_requirements"] for row in agents.values()):
        status = "needs_more_evidence"
    else:
        status = "ready_for_human_decision"
    return {"status": status, "criteria": criteria, "agents": agents, **shared_check}
