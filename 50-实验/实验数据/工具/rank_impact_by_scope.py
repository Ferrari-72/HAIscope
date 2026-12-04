"""Allocate retest slots to applicability candidates and out-of-scope controls."""

import re


# Task adapter. A cue retrieves a candidate and does not adjudicate applicability.
ATTRIBUTION = re.compile(
    r"[“”「」『』]|(?:他|她|你|人|网友|作者|对方|评论者).{0,8}(?:说|称|提到|发言|声称)"
    r"|有人|比如|转述|引用|引语|反驳|扣帽子|根据.{1,10}的说法|(?:app|应用|软件).{0,8}(?:核查|检测|记录)",
    re.I,
)


def attribution_signal(text):
    return ATTRIBUTION.search(text) is not None


def scope_order(base_order, active, budget, *, control_interval=4):
    if (len(base_order) != len(set(base_order)) or not set(active) <= set(base_order)
            or type(budget) is not int or not 1 <= budget <= len(base_order)
            or type(control_interval) is not int or control_interval < 2):
        raise ValueError("Expected a unique pool, a subset of applicability IDs and a valid budget")
    inside = iter(i for i in base_order if i in active)
    outside = iter(i for i in base_order if i not in active)
    result = []
    for slot in range(1, budget + 1):
        first, fallback = (outside, inside) if slot % control_interval == 0 else (inside, outside)
        case_id = next(first, None)
        result.append(next(fallback) if case_id is None else case_id)
    return result
