"""Derive a document function from a proposed directional evidence relation."""


def infer(answer, spans):
    evidence = {}
    for role in ("explanation", "action"):
        values = answer.get(role)
        if (not isinstance(values, list) or not 1 <= len(values) <= 2
                or any(type(i) is not int or not 1 <= i <= len(spans) or not spans[i - 1].strip()
                       for i in values)
                or len(set(values)) != len(values)):
            return {"function": "unknown", "status": "missing_or_invalid_evidence", "evidence": {}}
        evidence[role] = [spans[i - 1] for i in values]
    if set(evidence["explanation"]) & set(evidence["action"]):
        return {"function": "unknown", "status": "shared_evidence", "evidence": evidence}
    forward = answer.get("explains_actions")
    reverse = answer.get("actions_apply_explanation")
    if forward is True and reverse is False:
        return {"function": "action", "status": "one_direction_reported", "evidence": evidence}
    if forward is False and reverse is True:
        return {"function": "explanation", "status": "one_direction_reported", "evidence": evidence}
    return {"function": "unknown", "status": "direction_unresolved", "evidence": evidence}
