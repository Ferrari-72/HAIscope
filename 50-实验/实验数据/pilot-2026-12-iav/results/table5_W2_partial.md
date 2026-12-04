# Table 5｜W2 分流阶段结果

W2 共 10 个评估组，49 条样本。7 个决策检查点通过输入和记录哈希核对，五格标注逐条与原始模型响应一致。已完成组覆盖 32 条样本和 64 个样本与 Agent 配对。删除区域判定按 Task 7 的原有公式，从冻结区域和完整指南 G 的标注离线复算。[决策检查点](../runs/triage/checkpoints/W2) · [冻结分组](groups.jsonl) · [删除区域](regions.json)

| 组 | 样本数 | base | AA | L | N | R | 五格分流 | 只看理由 | 删除区域判定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| W2-eval-1 | 3 | 3/6 | 3/6 | 5/6 | 4/6 | 6/6 | gap | gap | other |
| W2-eval-2 | 6 | 0/12 | 1/12 | 1/12 | 1/12 | 2/12 | unresolved | execution | execution |
| W2-eval-3 | 5 | 5/10 | 6/10 | 7/10 | 6/10 | 10/10 | gap | gap | execution |
| W2-eval-4 | 7 | 7/14 | 10/14 | 13/14 | 10/14 | 12/14 | unresolved | gap | other |
| W2-eval-5 | 5 | 0/10 | 1/10 | 1/10 | 1/10 | 6/10 | gap | execution | execution |
| W2-eval-6 | 3 | 0/6 | 4/6 | 2/6 | 1/6 | 4/6 | unresolved | execution | execution |
| W2-eval-7 | 3 | 2/6 | 2/6 | 3/6 | 4/6 | 4/6 | unresolved | execution | execution |
| W2-eval-8 | 3 | — | — | — | — | — | — | — | execution |
| W2-eval-9 | 7 | — | — | — | — | — | — | — | other |
| W2-eval-10 | 7 | — | — | — | — | — | — | — | execution |

前 7 组的 base、AA、L、N、R 正确数分别为 17、27、32、27、44，各格分母均为 64，无效均为 0。最后 3 组共 17 条样本，尚缺决策检查点。

| 判定方式 | 与删除区域组级判定一致 | 将组判定用于组内样本后，与样本判定一致 |
| --- | ---: | ---: |
| 五格分流 | 0/7 | 2/32 |
| 只看理由 | 4/7 | 17/32 |

匹配率覆盖已完成的 7 组。删除区域是受控试点的判定依据之一。独立 oracle 规则表的实际裁决尚缺，W1/W3 仍缺正式分流结果。

## W1/W3 删除区域离线判定

用同一 Task 7 公式，将冻结的删除区域和 G 标注应用于两世界的全部评估组。复算读取冻结参考标签，未调用模型。

| 世界 | 评估组 | 样本数 | Agent 与样本配对 | 组级 execution | 组级 other | 组级 mixed | 配对 gap | 配对 execution | 配对 other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 | 10 | 42 | 84 | 7 | 2 | 1 | 14 | 53 | 17 |
| W3 | 9 | 46 | 92 | 7 | 2 | 0 | 18 | 53 | 21 |

W1 的 mixed 为 eval-8，other 为 eval-1 和 eval-9。W3 的 other 为 eval-1 和 eval-4。其余组均为 execution。两世界的实际分流输出及独立 oracle 规则表裁决仍缺。[冻结分组](groups.jsonl) · [冻结删除区域](regions.json)
