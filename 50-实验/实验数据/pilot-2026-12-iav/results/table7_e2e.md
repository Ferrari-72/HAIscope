# Table 7｜W2 端到端对照

## 固定种子标签回放（266 条 test）

Task 13 的 W2 标签轨迹中，固定的 R 组 EIG 回放（ε=0.1，seed=0）询问了 `socialtc-1325`，得到「点评评价」，随后以 0.917476 的后验选中 R-broad。Task 13 用标签更新后验，理由在选择后附加。当前队列仍缺 131 个理由，固定会话的正式交付文件待生成。R-broad 的接受决定为 `pending`，据此回放交付版本为 G-2 v1.0。[标签轨迹](../runs/asking/W2/label_trials.json) · [理由队列](../runs/asking/W2/reason_queue.json) · [接受记录](../runs/accept/W2.json)

按 Table 7 的样本口径，A/B 各核查 40 次，两个集合的并集有 40 个 test ID。开发反馈与 test 交集为 0。对余下 266 条 test 使用同一参考标签复算，所有单元的无效数均为 0。

| Agent | G-2 初始版 | G 完整指南 | 回放交付 v1.0 | baseline 直接追加 |
| --- | ---: | ---: | ---: | ---: |
| A | 211/266 | 216/266 | 211/266 | 216/266 |
| B | 214/266 | 219/266 | 214/266 | 217/266 |

按生产汇总的每 Agent 口径，方法计 106（60 seed + 5 fill + 1 问题 + 40 次核查），baseline 计 118（60 seed + 58 个不同 dev ID）。两列预算不同。baseline 的 fill 和随机抽取合计 60 次模拟判读。[冻结测试参考](../data/refs.jsonl) · [反馈清单](feedback_used.json)

## 全 306 条 test 快照

下表直接读取冻结的 306 条 W2 test 参考与 rep0 标注。无效输出计入分母。W2 七个候选均为 pending，当前受控试点交付 G-2 的 v1.0 原版。固定 Task 13 交付会话尚缺，因此这里未按选中候选排除 IAV 样本；这两行不能作为计划中的正式等预算 Table 7。

| 世界 | Agent | G-2 初始版 | G 完整指南 | 交付 v1.0 | baseline 直接追加 | 方法预算 | baseline 预算 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| W2 | A | 239/306（78.10%，无效 0） | 244/306（79.74%，无效 0） | 239/306（78.10%，无效 0） | 244/306（79.74%，无效 0） | 会话未完成，待核 | 60 seed + 58 dev = 118 个不同 ID |
| W2 | B | 244/306（79.74%，无效 0） | 249/306（81.37%，无效 0） | 244/306（79.74%，无效 0） | 249/306（81.37%，无效 0） | 会话未完成，待核 | 60 seed + 58 dev = 118 个不同 ID |

准确率为同一 306 条 test 上的标签一致率。全量快照保留了固定种子回放剔除的 40 个 IAV ID。W1、W3 均缺本阶段交付输入。test 曾参与删除世界筛选。

来源：[冻结数据](../data/socialtc.jsonl) · [参考](../data/refs.jsonl) · [G-2 标注](../runs/ann/socialtc/G-2) · [G 标注](../runs/ann/socialtc/G) · [baseline 标注](../runs/ann/socialtc/W2-baseline) · [W2 接受决定](../runs/accept/W2.json) · [试点交付指南](../deliver/W2/guide_v1.0.md)。
