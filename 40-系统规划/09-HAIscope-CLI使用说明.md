# HAIscope CLI 使用说明

在工作库根目录运行。需要 Python 3.10 或更新版本。输出文件或目录须使用新名称，父目录须已存在。模型请求只发送到用户配置的本机回环地址。

```powershell
$cli = '50-实验/实验数据/工具/haiscope.py'
```

## 从原始样本启动并接续审核

先启动本机模型服务。准备初版指南、原始案例、标签配置和模型端点。下面两条命令在工作区根目录运行，`session` 和 `session-result` 都是新的目录名。

```powershell
python -B $cli start 'guide.md' 'cases.json' 'annotation-config.json' 'endpoints.json' 'session'
python -B $cli resume . 'session' 'review-spec.json' 'session-result'
```

第一条命令完成模型标注与证据初筛。`session/triage.json` 指出待核对的争议和证据问题。`session/batch/annotations.json` 保存各 Agent 的原始标注记录。`session/delivery/guide.md` 为完整初始指南。所有步骤成功时才写出 `session/manifest.json`。中断时保留日志，可在新目录重新启动。

运行第二条命令前，按下方格式准备规则协议、独立资格判断及已记录的反馈。`review-spec.json` 示例为 `{"protocol":"protocol.json","reviews":"reviews.json","feedback":"review/feedback.json","baseline_agent":"local-a"}`。字段路径相对工作区根目录。审核者散列以 `session/frozen/cases.json` 和 `session/frozen/guide.md` 的实际字节为准。`baseline_agent` 和 `baseline` 必须二选一。使用 `baseline_agent` 时，请在标注配置中用协议里的类名作为标签，系统从该 Agent 的标注取原标签和理由。若原标注使用数字编码，提供 `baseline` 文件明确传入类名与原理由。

新增诊断发现或反馈时，将材料另存成新文件，再由 `findings` 或 `feedback` 引用。省略这两个字段时读取启动目录里的空数组。接续规范还可提供 `proposal`、`impact`、`evaluation` 或 `acceptance`。结果在 `session-result/`，其中 `delivery/guide.md` 始终提供完整指南，`manifest.json` 标记哪些步骤已经完成、哪些需要证据或接受记录。

新协议的 `cases` 可以先写成 `[]`。待答问题见 `session-result/plan/report.json`。重跑时沿用同一工作区和启动目录，以原始 `review-spec.json` 或 `session-result/resume/review-spec.json` 为输入，并指定新的输出目录。`session-result/resume/round-spec.json` 记录当次整轮运行的审计输入。

可以从 `session/triage.json` 的 `category_pair_candidates` 中选一个任务和类别对，生成审核规范所需的 `protocol.json`。名称须与报告中的 `task` 和 `categories` 一致。

```powershell
python -B $cli propose-protocol 'session/triage.json' 'session/frozen/guide.md' '商品分类' '收纳用品' '展示用品' 'protocol.json'
```

协议保留原指南条款和建议复核的案例编号。对三种主功能分别列出选第一类、选第二类和沿用旧规则的组合。`cases` 初始为空。提供资格审核后，系统保留原始案例的 `task`。其他任务的案例标为 `outside_protocol_task`，不会出题或暂定改标。生成的候选条文也会写明适用任务。

其他任务可在 `propose-protocol` 中加 `--conditions conditions.json`。文件将条件编号映射到可直接放进指南的单行描述，例如 `{"storage":"主要用途为长期收纳","display":"主要用途为短期展示"}`。资格审核的 `function` 字段仍用来保存条件编号，每案选一个条件，无法判定时填 `unknown`。自定义条件会显示在审核包和边界题中。自动生成支持最多五个条件。更多条件可直接在协议中填写 `conditions` 和各候选规则的 `decisions`。

用 `prepare-qualification` 为每位审核者生成一份空白审核包。默认使用协议建议的案例，可重复传 `--case-id` 指定其他同任务的未审案例。

```powershell
python -B $cli prepare-qualification 'protocol.json' 'session/frozen/guide.md' 'session/frozen/cases.json' 'reviewer-a' 'review-a.json'
python -B $cli prepare-qualification 'protocol.json' 'session/frozen/guide.md' 'session/frozen/cases.json' 'reviewer-b' 'review-b.json'
```

审核者参照包内原文和指南条款，独立填写 `reviews`。按「合并新案例的独立资格审核」一节填写资格、第三类竞争、主功能和逐字证据。完成后，将两个审核包合成以下命令生成的 `reviews.json`，再运行 `resume`。

```powershell
$packets = @(
    (Get-Content -Raw -Encoding utf8 'review-a.json' | ConvertFrom-Json)
    (Get-Content -Raw -Encoding utf8 'review-b.json' | ConvertFrom-Json)
)
ConvertTo-Json -InputObject $packets -Depth 12 | Set-Content -Encoding utf8 'reviews.json'
```

可先用下一节已有归档试跑，或使用本机模拟服务的软件烟测。烟测包含完整的类名配置、协议和审核输入。[烟测示例](../50-实验/实验数据/工具/test_haiscope_session_cli.py)

```powershell
python -B -m unittest discover -s '50-实验/实验数据/工具' -p 'test_haiscope_session_cli.py'
```

### 从待答问题继续到候选指南

首次审核要是省略了 `feedback`，下例使用 `session/feedback.json`。后续轮次改用该轮审核规范实际引用的反馈文件。若 `session-result/plan/report.json` 的 `next_question` 有值，使用本轮合并后的资格协议和启动时冻结的原文生成问题。

```powershell
$questionInputs = @('.', 'session-result/qualify/protocol.json', 'session/feedback.json', 'session/frozen/guide.md', 'session/frozen/cases.json')
python -B $cli question @questionInputs 'question.json'
```

请审核者读取 `question.json` 里的原文、条款和选项。保存原始答复，并按「提交单条边界反馈」一节准备 `answer.json`。答项中的 `packet_sha256` 复制自问题文件。

```powershell
python -B $cli feedback @questionInputs 'question.json' 'answer.json' 'feedback-next.json'
python -B $cli resume . 'session' 'review-next.json' 'session-next'
```

运行第二条命令前，复制原审核规范为 `review-next.json`，保持其中的原协议与资格审核文件路径，将 `feedback` 指向 `feedback-next.json`。如果人工已经明确选类，且剩余候选规则对该条件给出相同裁决，可以生成一份待审草案。

```powershell
python -B $cli suggest . 'session-result/qualify/protocol.json' 'feedback-next.json' 'session/frozen/guide.md' 'proposal.json' --revision-id round-1
```

`suggest` 按已确认的条件生成中文条文，放在唯一匹配的原条款后。草案引用协议、反馈和人工记录。若反馈仍未决、候选规则对该条件不一致，或原条款无法定位到唯一一行，命令会报出原因。也可按「编译候选和选择定向复测」一节手工准备 `proposal.json`。检查草案后，在 `review-next.json` 加入 `"proposal": "proposal.json"`，再执行 `resume` 编译候选。

`session-next/plan/report.json` 给出剩余候选规则与下一题。`session-next/draft/candidate-guide.md` 是包含其余章节的完整候选指南，`session-next/delivery/guide.md` 是当前交付版本。审核者可用候选指南做定向复测，再按后续章节记录接受决定。

### 从候选指南继续到发布

在 `review-next.json` 中提供 `impact`，其中 `pool` 指向未标注复测池、`revision` 指向修订范围，另填 `seed` 和 `budget`。这一轮 `resume` 会将选样报告写到 `session-next/impact/report.json`。复测案例文件为每个候选补上 `task`，并保持编号与原文一致。

也可以在生成 `proposal.json` 时，给 `suggest` 加 `--scope-audit 'session-result/qualify/audit.json'`，再让 `impact.revision` 指向同一份 `proposal.json`。系统用资格审核里的原文引文生成触发、边界和保护线索，同时记录贡献引文的案例编号。某类没有引文时使用条文或修订内容补充检索。选样结果是待核查队列，复测参考仍需审核者逐案确定。

若这批复测用于独立检查，在 `impact` 中设置 `"exclude_feedback_cases": true`。系统排除该轮反馈用过的案例编号和完全相同的原文，再生成定向、文本近邻和随机队列。使用单独的 `impact` 命令时可传 `--exclude-feedback feedback-next.json`。历史反馈缺少原文散列时，单独运行的命令只能按编号排除。报告会列出被排除的编号，`retest-freeze` 仍需接收原始复测池。改写或语义近重复的案例仍需人工核查。

```powershell
$base = 'session/frozen/guide.md'
$candidate = 'session-next/draft/candidate-guide.md'
python -B $cli retest-freeze $base $candidate 'retest-cases.json' 'annotation-config.json' 'session-next/impact/report.json' 'retest-frozen' --method automatic_impact --pool 'pool.json'
```

冻结后，先生成复测参考表，再用旧版指南和表内原文填写 `cases`。`stratum` 选 `target`、`neighbor` 或 `preserve`，`expected` 填预期标签，未决标签保留 `null`。

```powershell
python -B $cli retest-references 'retest-frozen' '独立审核记录说明' 'references.json'
```

```powershell
python -B $cli retest-run 'retest-frozen' 'endpoints.json' 'retest-results' --references 'references.json'
python -B $cli review-retest . $base $candidate 'retest-frozen' 'retest-results' 'references.json' 'retest-review.json'
```

传入 `--references` 时，运行器先校验已填参考表并保存原始字节，然后发送模型请求。评分会检查所用参考是否与运行前绑定的一致，可直接使用 `retest-results/references.json`。参考标签不会加入模型请求。

审核人可在 `retest-review.json` 检查目标错例、范围外近邻和应保持例。确认采纳后，按「打包人工接受的完整候选指南」一节创建 `acceptance.json`。其中 `base` 和 `candidate` 可复制自复测报告，`evidence` 指向该报告并记录散列值。

复制 `review-next.json` 为 `review-final.json`，加入 `"acceptance": "acceptance.json"` 后接续。接受记录里的 `revision_id` 须与候选修订一致。新的 `delivery/guide.md` 是人工接受的完整版本。

```powershell
python -B $cli resume . 'session' 'review-final.json' 'session-final'
```

如果审核结果是拒绝或暂缓，在相同格式的人工决定文件中把 `decision` 填为 `reject` 或 `defer`，并在 `review-final.json` 中用 `"decision": "review-decision.json"` 引用它。保留 `proposal`，省略 `acceptance`。接续输出的 `decision/` 保存版本绑定的决定，`delivery/guide.md` 继续交付当前指南。只有明确采纳才会生成 `publish/`。

## 一次运行和完整指南交付

用现有 SocialTC 开发记录复跑整轮，不需要启动模型。

```powershell
python -B $cli round . '50-实验/实验数据/haiscope-first-round-v1/round-spec.json' 'HAIscope-首轮输出'
```

整轮按证据整理、诊断、资格核查、选题、暂定应用、候选编译和影响选样运行。`manifest.json` 记录每步输入和产物的 SHA-256。即使没有采纳修订，`delivery/guide.md` 也会提供完整的当前指南。本例没有新的人工接受记录，交付的是基线指南。查阅[整轮输入](../50-实验/实验数据/haiscope-first-round-v1/round-spec.json)和[已运行清单](../50-实验/实验数据/haiscope-first-round-v1/output/manifest.json)。

用当前版本重跑此归档时，选样器源码散列和对应清单收据会更新。其余 11 个文件及选样业务结果均一致。[交付验收记录](../docs/test-reports/test-feature-20261202-152813.md)

自己的 `round` 输入文件使用工作库相对路径。填写 `guide`、`cases`、`annotations`、`findings`、`protocol`、`reviews`、`feedback` 和 `baseline`。没有新人工发现或反馈时，相关文件可写空数组。`proposal` 可以提供多处指南编辑。`impact` 可提供 `pool`、`revision`、`seed` 和 `budget`，用于定向选样。`evaluation` 可在获得复测输出后提供 `compiled_directory`、`cohort` 和 `runs`。`acceptance` 为明确记录的人工接受文件。

## 从原始样本调用本机模型

`cases.json` 为包含 `id`、`task`、`text` 的数组。`annotation-config.json` 列出 Agent 名称和标签域，例如 `{"agents":["local-a","local-b"],"allowed_labels":["收纳用品","展示用品"],"ask_guide_clauses":true}`。`endpoints.json` 按 Agent 名称给出 `url`（完整回环 `chat/completions` 地址）和已加载的 `model` 名称。先启动这些本地模型服务。

```powershell
python -B $cli annotate-freeze '指南.md' 'cases.json' 'annotation-config.json' 'annotation-frozen'
python -B $cli annotate-run 'annotation-frozen' 'endpoints.json' 'annotation-results'
```

使用 `annotation-results/annotations.json` 作为 `observe` 或 `round` 的标注输入。请求和原始响应随结果留存。无效响应与无法返回的请求会保留在审计中。Qwen2.5-1.5B 和 Qwen3.5-4B 的[本机烟测](../50-实验/实验数据/haiscope-first-round-v1/local-annotation-smoke-v2/batch/manifest.json)已实际完成标注并接续 `observe`、`diagnose`。

可在获取人工发现前先生成 `triage` 复核队列。工具按共同引用的逐字条款归纳跨 Agent 标签分歧、证据缺失和非逐字引文，重复次数按不同案例计算。无法定位共同条款的分歧单独列出。确认指南冲突、执行错误或参考争议时，再将审核结果录入 `findings`。

`category_pair_candidates` 汇总值得核查的具名类别对。不同 Agent 分别给出两种标签且各有指南引文时，系统按任务和类别对聚合案例，并保留两侧引用和同案出现的其他标签。即使两侧引用不同条款，也能进入类别对候选。审核者再核查两个类别的资格、第三类竞争和主功能。使用数字编码的标签仍保留在分歧报告中。

```powershell
python -B $cli triage '指南.md' 'cases.json' 'annotation-results' '待复核.json'
```

## 编译候选和选择定向复测

```powershell
python -B $cli draft . 'proposal.json' '候选指南'
python -B $cli impact '未标注复测池.json' '修订范围.json' '复测队列.json' --seed run-1 --budget 6
```

`proposal.json` 提供 `revision_id`、原指南的 `guide` 和 `guide_sha256`、带 `anchor` 与 `replacement` 的 `edits`，以及带路径与散列的 `evidence`。每个锚点必须在原指南中唯一，且编辑之间不能重叠。输出包含完整候选、差分和待审清单。参见[多处编辑示例](../50-实验/实验数据/haiscope-first-round-v1/inputs/development-proposal.json)。

复测池只含 `id` 和 `text`。修订范围包括 `behavior`、`trigger`、`exceptions`、`preserve`、`patch` 与原 `clauses`。输出同预算的定向、文本相似和固定种子随机队列。队列本身记录抽样方案，实际效果由后续独立参照配对计分。

## 执行定向新旧复测

```powershell
python -B $cli retest-freeze '指南.md' '候选指南/candidate-guide.md' 'cases.json' 'annotation-config.json' '复测队列.json' 'retest-frozen' --method automatic_impact --pool '未标注复测池.json'
python -B $cli retest-run 'retest-frozen' 'endpoints.json' 'retest-results'
python -B $cli retest-score 'retest-frozen' 'retest-results' 'references.json' 'retest-report.json'
```

冻结包绑定所选队列的顺序、两个完整指南、原文、模型配置和请求字节。每个 Agent 只接收所选案例的新旧请求。模型请求不含参考答案。运行结果保留标签、理由、引文和缺失状态。

`references.json` 提供 `frozen_manifest_sha256`、`reference_source`、`labels` 和 `cases`。`frozen_manifest_sha256` 取自冻结目录内 `manifest.json` 的原始文件散列。`cases` 对每条冻结题记录 `id`、`stratum` 和 `expected`。样本层使用 `target`、`neighbor` 或 `preserve`，未决预期写 `null`。在查看新版答案前记录独立参照和来源。评分逐 Agent 列出修复、误伤、不可用和未决，跨 Agent 一致以所有 Agent 都有标签的案例为分母。理由仍需单独核查。

`cross_agent.reference_alignment_by_stratum` 按样本层记录旧版和新版全员符合参考的案例，也列出新版一致但偏离参考、缺少可用标签，以及参考未决的案例。`fixed_to_all_match_ids` 要求旧版各 Agent 都有标签，至少一位修复，新版全员符合参考。

本机两种 Qwen 模型已按这条流程各完成一对 ToxiCN 新旧请求。另用 SocialTC 首轮清单验证从 10 条原文中只冻结排序指定的 6 条。[真实配对烟测](../50-实验/实验数据/haiscope-first-round-v1/paired-retest-smoke/report.json)

准备验收时，可将配对证据和确切的完整指南版本绑定。这样审核人能从同一份报告检查旧错例修复、旧正确例回归、不可用输出和理由复核缺口。

```powershell
python -B $cli review-retest . '指南.md' '候选指南/candidate-guide.md' 'retest-frozen' 'retest-results' 'references.json' '修订证据.json'
```

报告的旧指南和候选指南散列须与原复测冻结包吻合。确认采用后，可在 `publish` 的人工接受记录中引用该证据文件。发布会核对接受记录指向的指南与复测报告所绑定的版本。[版本绑定烟测](../50-实验/实验数据/haiscope-first-round-v1/paired-retest-smoke/version-review.json)

新运行的复测会在逐案报告中保留两侧的 `issues` 和 `guide_evidence_issues`。可用它们核对响应缺失、格式错误、理由缺失、引文与原文不符以及引用指南条款失败。标签仍可独立计分，例如标签可用而理由缺失时，报告会同时保留标签结果和理由问题。

要把理由审查纳入同一份报告，可给 `review-retest` 加 `--reason-review reason-review.json`。文件填写复测结果 `pairs.json` 的 `pairs_sha256`、`reviewer_id`、审核记录来源 `source` 和 `judgments`。每条判断用 `id` 和 `agent` 指定一对输出。`old` 和 `new` 各填 `supported`、`unsupported` 或 `null`，缺失理由时填 `null`。有理由但尚未判断的配对可省略。报告按 Agent 和样本层分别列出理由修复、退化、缺失、未决和未审。`same_label_regressed_ids` 标出标签相同但理由退化的案例。

可在复测前准备 `criteria.json`，给 `retest-freeze` 加 `--criteria criteria.json`。系统保存条件文件原始字节，`review-retest` 自动采用所冻结的条件。例如要求每个 Agent 修复至少一条目标标签，近邻和应保持层各有至少一条旧版正确且新旧均可用的配对，并且零标签退化。

```json
{
  "target_metric": "label",
  "min_target_repairs_per_agent": 1,
  "min_protection_pairs_per_stratum_per_agent": 1,
  "max_label_regressions_per_agent": 0,
  "max_reason_regressions_per_agent": null
}
```

针对理由修正可将 `target_metric` 写成 `reason`。要设置理由退化上限，请填非负整数并提交理由复核。报告保留条件散列、逐 Agent 结果和未达项。建议分为重新考虑修订、补充证据或提交人审。发布仍需明确的人工接受记录。

可选字段 `min_shared_target_label_repairs` 要求至少有指定数量的共同修复案例。共同修复指旧版每个 Agent 都有标签、至少一个 Agent 修正了错误，并且新版所有 Agent 都符合参考。各 Agent 修好不同案例仍计入各自修复数。

已有复测包也可在 `review-retest` 时另传 `--criteria criteria.json`。包内已有冻结条件时，所传文件必须与冻结文件逐字节相同。仅在审核时提供条件，报告将标记 `criteria_frozen: false`。

### 复测模型执行修正

若工作只涉及规则诊断或执行修正，可用 `{"mode":"diagnosis","findings":"review-findings.json"}` 作为 `resume` 的审核规范。它直接读取已保存的多 Agent 标注，生成 `diagnose/report.json` 和完整的 `delivery/guide.md`。资格合并、政策选题和暂定改标会标为跳过。此模式也支持数字标签，无需转换成类别名称。

```powershell
python -B $cli resume . 'session' 'execution-review.json' 'execution-diagnosis'
```

若审核确认原指南已有明确裁决，可用 `suggest-execution` 从诊断报告生成候选配置。命令只接收报告中分流为 `propose_execution_revision` 的案例。它引用旧条款并生成核查指令，保留原有 Agent、标签与引文选项。也可以手工填写 `execution_instruction`。

```powershell
python -B $cli suggest-execution 'execution-diagnosis/diagnose/report.json' 'session/frozen/guide.md' 'annotation-config.json' '案例编号' 'candidate-config.json'
```

按受影响条款准备复测池和选样报告，再用同一份指南冻结两侧请求。

```powershell
$guide = 'session/frozen/guide.md'
python -B $cli retest-freeze $guide $guide 'retest-cases.json' 'annotation-config.json' '复测队列.json' 'retest-frozen' --method automatic_impact --pool 'pool.json' --candidate-config 'candidate-config.json'
```

后续使用同样的 `retest-run` 和 `review-retest` 命令。`review-retest` 的两个指南参数都传 `$guide`。报告的 `execution_config_sha256` 记录两份配置的散列值。

确认采用后，按「打包人工接受的完整候选指南」一节准备 `execution-acceptance.json` 的人工决定字段。`guide` 引用原指南，`base` 和 `candidate` 分别引用原配置和候选配置，`evidence` 引用复测报告。四项都填写工作区相对 `path` 和文件 `sha256`。

```powershell
python -B $cli publish . 'accepted-execution' --execution --acceptance 'execution-acceptance.json'
```

交付目录包含原指南 `guide.md`、可直接用于下一轮 `start` 的 `annotation-config.json`、上一个配置、复测报告和接受记录。

## 重放已有案例并导出完整指南

```powershell
python -B $cli replay . 'HAIscope-回放'
```

- `archived-workflow/` 保存开发证据回放，包括诊断、待审题、标签和理由影响、散列值及历史交付快照。
- `guide-delivery/` 提供完整的 `SocialTC.md` 和 `ToxiCN.md`。同目录的 `manifest.json` 记录版本、采纳项和待审决定。这两个指南目前均沿用基线。清单收录了 SocialTC 跨模型回归和 ToxiCN 理由复核的开发证据。

## 从原始标注准备诊断

先将保存的模型返回整理为 `标注.json`，并为有依据的审核结论准备 `审核发现.json`。三个输入文件均为 JSON 数组。一次使用一份冻结指南。

```powershell
python -B $cli observe . '冻结指南.md' '案例.json' '标注.json' '审核发现.json' '观察包'
python -B $cli diagnose '冻结指南.md' '观察包/observations.json' '诊断.json'
```

`案例.json` 保存唯一案例编号和完整原文。

```json
[{"id": "box-1", "task": "商品分类", "text": "商品装在木盒内。"}]
```

`标注.json` 每行保存一个响应。每个 `request_id` 唯一，同一案例可有多条响应。`label` 可用文本、整数或 `null`，`reason` 和 `quote` 可用文本或 `null`。`quote` 为一段逐字引文。

```json
[
  {
    "request_id": "run-1",
    "case_id": "box-1",
    "agent": "agent-a",
    "label": "展示用品",
    "reason": "木盒仅用于展示。",
    "quote": "商品装在木盒内。"
  }
]
```

`审核发现.json` 每案最多一条，按 `request_id` 指向具体响应。`reason_span` 须逐字出现在该响应的理由中，`guide_clauses` 须逐字出现在冻结指南中。`record.path` 指向工作库中的审核原始记录，`record.excerpt` 须逐字出现在该记录中。例如，先在工作库内保存写有「原文未说明木盒只用于展示。」的 `review.md`。

```json
[
  {
    "request_id": "run-1",
    "reviewer": "reviewer-a",
    "record": {"path": "review.md", "excerpt": "原文未说明木盒只用于展示。"},
    "reason_span": "仅用于展示",
    "guide_clauses": ["以商品的主要用途为准。"],
    "unsupported_claim": true,
    "competing_rules": false,
    "reference_conflict": null
  }
]
```

`observations.json` 收录有记录支持的审核判断，按原值保留 `true`、`false` 和 `null`。没有审核发现时输入 `[]`，仍可生成 `audit.json`。审计包含全部响应、跨 Agent 标签分歧、引文质量、审核记录和输入散列。标签分歧与引文质量供复核。语义判断由审核提供。

## 诊断已有的结构化案例观察

要记录修正方向，在审核发现或结构化观察中填写 `guide_resolution`。`explicit` 表示旧指南已有明确裁决，`missing` 表示需要补充政策决定，`unresolved` 表示证据未能判定。用 `execution_mismatch` 记录 Agent 是否偏离明确旧规则，值为 `true`、`false` 或 `null`。填写时应在审核记录中写明依据。

报告的 `correction_route` 提示下一步。明确旧规则且发现执行错误时，可准备执行修正。指南缺少决策时，进入政策反馈流程。参考答案有争议时先审参考。指南裁决未决或审核对旧规则的判断互相冲突时，先复核旧规则。历史记录仍可按原字段重放。

```powershell
python -B $cli diagnose '冻结指南.md' '观察.json' '诊断.json'
```

`观察.json` 为案例数组。每条使用唯一 `id`，注明任务、审核者、证据和指南原文。以下字段中的指南引文须逐字出现在输入指南中。

```json
[
  {
    "id": "box-1",
    "task": "商品分类",
    "guide_clauses": ["以商品的主要用途为准。"],
    "reviewer": "reviewer-a",
    "evidence": "商品正文同时列出收纳和展示用途。",
    "unsupported_claim": false,
    "competing_rules": true,
    "reference_conflict": null
  }
]
```

三个判断分别表示理由含无依据的推断、规则可能竞争、参考答案存在冲突。可填 `true`、`false` 或 `null`。`null` 保留为未决。报告保存逐案判断及输入散列值。两个或更多案例的任务、条款集合及诊断结果相同时，`repeated_patterns` 列出该模式与案例编号。该报告可用于编写下一步的选题协议。

## 合并新案例的独立资格审核

先在原协议中确定两类、旧指南条款和候选规则。新案例文件是包含 `id` 和完整 `text` 的 JSON 数组。审核者各自依据同一份冻结指南和案例文件作答，保存自己的审核后再合并。至少需要两个不同的审核者标识。

```powershell
python -B $cli qualify '原协议.json' '冻结指南.md' '新案例.json' '独立审核.json' '资格审核'
python -B $cli plan . '资格审核/protocol.json' '反馈.json' '冻结指南.md' '选题.json'
```

`独立审核.json` 包含每位审核者各自提交的一条记录。`cases_sha256` 和 `guide_sha256` 分别为新案例文件和冻结指南的原始字节散列值，可用 `Get-FileHash -Algorithm SHA256` 取得，再转为小写。以下是一位审核者的记录示例。将至少两份独立记录放入同一个 JSON 数组。

```json
{
  "reviewer_id": "reviewer-a",
  "cases_sha256": "新案例文件散列值",
  "guide_sha256": "冻结指南文件散列值",
  "reviews": [
    {
      "id": "case-1",
      "qualifications": {"生活常识": "yes", "百科知识": "yes"},
      "third_competitor": "no",
      "function": "action",
      "evidence": {
        "qualifications": {"生活常识": ["具体建议原文"], "百科知识": ["知识解释原文"]},
        "function": ["用于判断主功能的原文"]
      }
    }
  ]
}
```

- 两类资格和第三类竞争填写 `yes`、`no` 或 `unknown`。`yes` 须各自给出逐字引文。第三类竞争填 `no` 时可省略 `evidence.third_competitor`。
- 主功能填写 `action`、`explanation`、`balanced` 或 `unknown`。前两项须至少给一段逐字引文。`balanced` 须给两段不同引文，分别支持两种功能。CLI 核对引文是否出现，审核者判断引文支持的含义。
- 任一审核者漏填、缺少必需引文或给出不同判断时，相应字段为 `unknown`。例如，有人判断第三类竞争成立、另一人判断没有时，该案仍未决。已有案例和反馈不需要重做。

输出的 `protocol.json` 在原协议上追加新案例，可直接供 `plan` 或 `apply` 读取。新编号与原编号重复时命令报错。`audit.json` 保存各审核者的原始和有效判断、引文、缺失、共识及文件散列值。

## 规划新案例的反馈问题

```powershell
python -B $cli plan . '协议.json' '反馈.json' '冻结指南.md' '选题.json'
```

- 协议列出两个类别、冻结指南里的原条款、至少两个候选规则和案例。每条规则提供 `action`、`explanation`、`balanced` 的决定。每个案例提供两类资格、第三类竞争和主功能。 [协议样例](../50-实验/实验数据/SocialTC-边界反馈回放-v1/protocol.json)
- 反馈按 `case_id` 记录。首次选题可输入空数组 `[]`。有反馈时，用 `record.path` 和 `record.excerpt` 绑定工作库中的原始记录。 [反馈样例](../50-实验/实验数据/SocialTC-边界反馈回放-v1/historical-feedback.json)
- 输出记录下一题、选项、候选规则、反馈轨迹和未决案例。`next_question` 为 `null` 时，可读 `status` 和 `not_answerable_case_ids` 查看停点。`input_sha256` 绑定输入和已引用的人审记录。
- 候选规则尚未给出预测时，任何答项都保留该规则。只有至少两条规则给出不同裁决时，系统才会提出可区分它们的问题。若能缩小分歧但无法保证完全区分，报告标为 `partial_scope_on_answerable_cases`，并保留 `worst_case_questions: null`。

### 提交单条边界反馈

```powershell
python -B $cli question . '协议.json' '反馈.json' '冻结指南.md' 'cases.json' '选题包.json'
python -B $cli feedback . '协议.json' '反馈.json' '冻结指南.md' 'cases.json' '选题包.json' '人类答项.json' '更新反馈.json'
```

`question` 从已冻结材料生成下一道题。需要有可区分候选规则的题目，才会附带原文、条款、取舍选项和适用前提。`cases.json` 至少提供题目的 `id` 和 `text`。

`人类答项.json` 填 `packet_sha256`、`reviewer_id`、所选的 `kind` 和存在于工作区的 `record.path` / `record.excerpt`。选一个类别时另填 `label`。明确选类别或沿用旧流程时须先确认 `accepted_both_categories`。未决和拒绝题目所给选项也可记录。`更新反馈.json` 保留原来的反馈历史，可直接交下一次 `plan` 或 `round`。[已有人工反馈复跑](../50-实验/实验数据/haiscope-first-round-v1/feedback-smoke/plan-after.json)

用已有人工标签演练时，先运行 `question`，再用 `feedback-reference` 提交该题的现有参考。输入 `answers.json` 包含来源文本 `source` 和 `labels` 数组。每行填写 `id`、`label` 及原文 UTF-8 字节的 `text_sha256`。只有编号、原文和可选标签都匹配时才记录。保留答案库原文件以便后续复核散列。

```powershell
python -B $cli feedback-reference @questionInputs 'question.json' 'answers.json' 'feedback-next.json'
```

反馈只保存当前题的标签，记录标为 `existing_reference`。这条记录用于开发反馈，已读的该题答案仍需与独立留出判断分开记账。

## 暂定应用反馈后的候选规则

```powershell
python -B $cli apply . '协议.json' '反馈.json' '冻结指南.md' '原输出.json' '暂定结果.json'
```

原输出按案例编号记录标签和理由，两者均可填 `null`。每个编号必须出现在协议中。示例为 `{"example": {"label": "生活常识", "reason": "提供生活建议。"}}`。

命令先回放反馈，再核查每案的资格、第三类竞争和主功能。若旧标签缺失，或遇到范围外、未决、暂缓、规则分歧或相同标签，输出保留原标签和理由。只有通过检查且剩余规则一致给出不同标签时，才输出暂定标签，清空旧理由并设置 `needs_reason_verification`。人审反馈和待复测案例走同一套检查。

报告逐案记录原输出、门槛结果、剩余规则决定和最终动作。`guide_state` 保持 `candidate_only`，用户可把暂定结果用于后续复测。

## 评估新样本的 A/B/C 配对结果

```powershell
python -B $cli evaluate '反馈版本' '冻结队列.json' '模型输出.json' '复测结果.json'
```

- `反馈版本` 含 `A.md`、`B.md`、`C.md` 和 `report.json`，可用现有的 `feedback_comparison.py compile` 生成。报告保存三个提示的 `prompt_sha256`，以及已用于开发的 `development_case_ids`。 [编译说明](../50-实验/人工审核/README.md#反馈方式对照的导出与计分)
- 冻结队列为 `{"labels": [0, 1], "cases": [{"id": "example", "stratum": "target", "expected": 1}]}`。`stratum` 可选 `target`、`neighbor`、`preserve`。`expected: null` 表示未决。
- 模型输出为数组。每条含 `agent`、正整数 `slot`、`cohort_sha256` 和 `conditions`。`conditions` 必须含 `A`、`B`、`C`。每个条件含对应的 `prompt_sha256` 和 `labels`，例如 `{"example": 1}`。缺失或 `null` 标签计入该条件的缺失。
- 输出按 Agent、轮次和样本层记录修复、回归、缺失、未决和跨轮标签稳定性。它同时保留共享配对口径和以原版 A 为基础的结果。

## 打包人工接受的完整候选指南

```powershell
python -B $cli publish . 'HAIscope-指南发布' --acceptance '人工接受.json'
```

审核者确认完整候选、原指南和验证记录后，填写下列 JSON。`base`、`candidate` 和 `evidence` 的 `path` 相对工作库根目录，`sha256` 填对应文件的原始字节散列值。PowerShell 可用 `(Get-FileHash -Algorithm SHA256 -LiteralPath '文件路径').Hash.ToLowerInvariant()` 生成散列值。

```json
{
  "decision": "accept",
  "reviewer_kind": "human",
  "reviewer_id": "审核者标识",
  "revision_id": "修订标识",
  "reason": "人工接受理由",
  "base": {"path": "原指南.md", "sha256": "原指南散列值"},
  "candidate": {"path": "完整候选指南.md", "sha256": "候选指南散列值"},
  "evidence": {"path": "验证记录.json", "sha256": "验证记录散列值"}
}
```

输出包含 `guide.md`、`previous-guide.md`、`changes.diff`、`acceptance.json` 和 `manifest.json`。清单记录新旧版本及验收证据的散列值，可据此核对差分或回退。

## 已有工具的输入和接续点

| 阶段 | 现有输入 |
| --- | --- |
| 多模型标注 | `multimodel_diagnostic.py` 读取运行目录中的 `guides/<任务>.md`、`configuration/frozen-models.json` 和 `cases.json`。样本含 `id`、`task`、`text`、`sampling_type`。当前配置要求 SocialTC 和 ToxiCN 各有 3 条接口检查题与 30 条诊断题，参考答案另存。 [样例运行目录](../50-实验/实验数据/2026-11-09-ToxiCN-SocialTC多模型诊断/README.md) |
| 候选与复测 | `compile_guide_revision.py` 根据含旧条款、证据和补丁的提案生成完整候选，当前编译器仅支持末尾追加单行。配对评分使用冻结清单、旧版输出和同一模型的新版输出。 [候选编译与复测](../50-实验/人工审核/修订与定向验证-v1.md) |

新任务需要按 `observe` 的输入格式整理已保存的模型响应和人审证据。生成诊断后，根据报告编写候选规则，通过 `qualify` 汇总新案例的独立审核。把暂定改标及其理由复核结果纳入冻结复测或候选指南。
