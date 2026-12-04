"""Prepare a candidate execution instruction for a reviewed guide clause."""

import json

from annotate_local_batch import read_config
from replay_diagnostic_selection import digest


def suggest_execution(diagnosis_path, guide_path, config_path, case_id):
    from haiscope import validate_clauses

    diagnosis = json.loads(diagnosis_path.read_bytes())
    guide_raw = guide_path.read_bytes()
    if (diagnosis.get("scope") != "structured_case_observations"
            or diagnosis["input_sha256"]["guide"] != digest(guide_raw)):
        raise ValueError("Diagnosis does not match the frozen guide")
    matches = [row for row in diagnosis["observations"] if row["id"] == case_id]
    if len(matches) != 1 or matches[0].get("correction_route") != "propose_execution_revision":
        raise ValueError("The case must have a confirmed execution correction route")
    clauses = matches[0]["guide_clauses"]
    validate_clauses(clauses, guide_raw.decode("utf-8-sig"), "Execution correction")
    references = "\n".join(f"「{clause}」" for clause in dict.fromkeys(clauses))
    instruction = ("下列旧条款与当前样本相关时，先用样本原文核对条款的适用条件和排除条件，再按原条文裁决。"
                   "在理由中只陈述原文支持的事实。证据不足时，明确指出缺少的依据，并按原指南处理。\n" + references)
    config = read_config(config_path.read_bytes())
    previous = config.get("execution_instruction")
    if previous is not None:
        if instruction in previous:
            raise ValueError("The execution check is already present in the baseline config")
        instruction = previous + "\n\n" + instruction
    return {**config, "execution_instruction": instruction}
