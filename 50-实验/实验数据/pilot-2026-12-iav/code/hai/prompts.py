SYSTEM_ANNOTATE = """你是标注员。严格按照下面的标注指南，为给出的文本选择唯一一个最符合的标签。
{exec_config}
=====标注指南开始=====
{guide}
=====标注指南结束=====
只输出一个JSON对象：{"label": "<必须是以下之一：{labels}>", "rule": "<你依据的指南章节标题>", "reason": "<一句话理由，不超过60字>"}"""

USER_ANNOTATE = """{hint}待标注文本：
{text}"""

L_HINT = "提示：请特别对照指南中{titles}这几节的成立条件和排除条件，再作判断。\n"
N_HINT = "提示：请完整、仔细地阅读这条文本，确认理解全文意思后，再作判断。\n"

RULE_EXTRACT_PROMPT = """下面是一份标注指南。请只根据指南原文，整理类别「{label}」的规则条目。
输出JSON：{"conditions": ["<成立条件，每条≤40字>"], "exclusions": ["<排除条件，每条≤40字>"], "priority_over": ["<指南写明本类优先于的类别名>"], "competes_with": ["<指南提到容易与本类混淆的类别名>"], "source_title": "<该类别所在章节标题>"}
原文没写的内容不要补，对应字段留空列表。类别名必须取自：{labels}
=====指南=====
{guide}"""

RULE_INFER_PROMPT = """下面是一份标注指南、类别「{label}」现有的规则条目，以及若干人工标为「{label}」的样本。
请找出这些样本共有、但现有条目没有写到的成立条件，以及从样本中能看出的、与其他类别的竞争关系。
输出JSON：{"conditions": [...], "competes_with": [...]}。只写现有条目里没有的内容；没有就输出空列表。每条≤40字，类别名必须取自：{labels}
=====指南=====
{guide}
=====现有条目=====
{entry}
=====样本=====
{examples}"""

GROUP_SUMMARY_PROMPT = "以下样本被模型以相同方式标注。用一句话（≤80字）概括它们的共同错误模式，不要提样本编号。"

EXECUTION_CHECKLIST_PROMPT = '下面这些样本的标注错误，指南本身有明确规定，是模型执行出了问题。请写一段不超过150字的"执行检查清单"，告诉标注员在下结论前按什么顺序核对指南中已有的哪些条款。不得新增或修改任何标签定义。'

GEN_PROMPT = """下面是一份标注指南，以及若干被标错的样本（含正确标签{reason_clause}）。指南在这些样本涉及的类别边界上可能写得不够清楚。
请写出三条不同宽窄的补充规则，用于加进指南：
- narrow：只覆盖与这些样本特征高度相同的情况；
- medium：概括成一条一般规则；
- broad：写成更强的优先规则。
每条输出：{"target_title": "<要加入的指南章节标题>", "op": "add_exclusion|add_priority|refine_condition|add_example", "text": "<加入指南的文字，≤150字>", "applies_when": "<适用条件，≤60字>", "excludes": "<排除条件，≤60字>"}
只输出 {"narrow": {...}, "medium": {...}, "broad": {...}}。不要提及样本编号。
=====指南=====
{guide}
=====样本=====
{examples}"""

SCOPE_PROMPT = """规则适用条件：{applies_when}
排除条件：{excludes}
文本：{text}
这条文本是否满足适用条件、且不满足排除条件？只回答：是 或 否"""

ORACLE_BASIS_PROMPT = """根据以下 oracle 规则表、样本文本和参考标签，判断标对这条样本的依据是 origin="guide" 的条目，还是 origin="inferred" 的条目。若无依据，选 none。
只输出 JSON {"basis": "guide"|"inferred"|"none"}。
=====oracle 规则表=====
{oracle_rules}
=====样本文本=====
{text}
=====参考标签=====
{reference_label}"""

REASON_ONLY_PROMPT = """根据初始指南、组内样本和两个 Agent 的标签和理由，判断错误是指南没写清（gap），还是指南写清了但模型没做对（execution）。
只输出 JSON {"type": "gap"|"execution"}。
=====初始指南=====
{guide}
=====组内样本、标签和理由=====
{examples}"""

SIM_USER_REASON_PROMPT = """下面是一条文本、用户给出的标签和当前标注指南。请从用户角度用一句话说明这条文本为什么属于该标签。根据文本的具体特征解释，不引用指南条文，不提样本编号，理由不超过60字。
只输出 {"reason": "<一句话理由>"}。
=====当前指南=====
{guide}
=====文本=====
{text}
=====用户给出的标签=====
{label}"""


def execution_checklist_prompt(context: str) -> tuple[str, str]:
    return EXECUTION_CHECKLIST_PROMPT, context
