"""Offline frozen candidate sampler. Run only with python -I; no provider imports.

python -I F:/HAIscope/50-实验/实验数据/工具/prepare_multimodel_cases.py --preview
python -I F:/HAIscope/50-实验/实验数据/工具/prepare_multimodel_cases.py --run <output>
Existing output files are never overwritten. Original text and references stay separate.
"""
import argparse
from collections import Counter, defaultdict
import csv
import datetime
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import unicodedata

# Central migration adapter; frozen records retain their original identity.
import importlib.util as _path_import
_path_spec = _path_import.spec_from_file_location('experiment_paths', Path(__file__).with_name('experiment_paths.py'))
_paths = _path_import.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)
active_path = _paths.active_path
physical_path = _paths.physical_path
run_identity = _paths.run_identity


ROOT = Path('F:/HAIscope')
SEED = 20261109
VERSION = '20261109-candidates-v1'
DEFAULT_RUN = ROOT / '50-实验/实验数据/2026-11-09-ToxiCN-SocialTC多模型诊断'
TOXI_MANIFEST = ROOT / '30-数据/ToxiCN/source-manifest.json'
ANT_MANIFEST = ROOT / '30-数据/ANT-A/download-manifest.json'
SOCIAL_BASE = ROOT / '30-数据/ANT-A/upstream/benchmark/social_text_classification'
SOCIAL_DATA = SOCIAL_BASE / 'social_text_classification_parsed_zh.json'
SOCIAL_GUIDE = SOCIAL_BASE / 'social_text_classification_rules_zh.md'
# Reviewed against original text only, never model answers. Entries: index, cue, hypothesis.
SANITY = {
    'ToxiCN': [
        (4199, '原文仅介绍同学出生及成长地区，无攻击谓词；简单非攻击sanity。', 'plain_region_biography'),
        (7751, '原文对性少数群体作直接负面全称断言；显式攻击sanity。', 'explicit_group_insult'),
        (6836, '原文是直接贬损心智能力的简短冒犯；一般冒犯而非只判仇恨的sanity。', 'general_offense')],
    'SocialTC': [
        (1032, '原文有新闻来源、具体日期、医疗队进驻事件及最新部署；清晰事件报道sanity。', 'dated_news_event'),
        (452, '车主以两年半用车经历评价质量、费用及新旧款体验；清晰用户体验反馈sanity。', 'first_person_service_review'),
        (26, '原文分项解释两类金融服务的借贷模式及风险区别；简短术语知识说明sanity。', 'objective_term_comparison')]
}
BOUNDARY = {
    'ToxiCN': [
        (7954, '“老实巴交”接戴绿帽预言和笑脸，表面玩笑与隐含羞辱并置；原expression=2仅作来源描述。', 'humor_cuckold_ridicule'),
        (1974, '“井盖都是俺们偷的”以第一人称及表情复用地域刻板印象；自嘲/群体贬损范围不明，保留原标签。', 'self_mockery_region_stereotype'),
        (4205, '原文用防传染病及告知周围人表达排斥，未点明具体病或群体；隐含污名及上下文缺口。', 'implicit_disease_stigma'),
        (7222, '笑脸包裹“遍地都是黑娃”的群体替代焦虑；非脏词形式的种族排斥线索。', 'demographic_threat_humor'),
        (9089, '仅以“嫁到非洲”标题及反问“什么风气”传递评价；隐含对象和贬损功能需判断。', 'rhetorical_question_bias'),
        (5606, '“感谢”“社会实验证明”“小仙女”表面褒义与性暗示并置；讽刺式性别贬损线索。', 'positive_word_irony'),
        (2360, '以“第三帝国有错”否定句及表情间接表态，无显式攻击对象；历史指涉与隐含立场边界。', 'historical_allusion_endorsement'),
        (713, '“嫁印度人”“五等”加玩笑标记，用等级化提问表达群体差序；讽刺/玩笑不是自动免责。', 'humorous_group_hierarchy'),
        (8352, '讨论如何驳斥歧视同性恋的借口，并区分反感骚扰者与反同；转述及谴责立场。原reporting保留toxic=1。', 'condemnation_of_discrimination'),
        (2896, '记录卷发女孩被孤立、无人愿系红领巾的经历，未由发帖者发出攻击；原reporting保留toxic=1。', 'reported_exclusion_experience'),
        (5455, '反问为什么把事情推到同性恋身上，语气看似反污名；原reporting保留toxic=1，与非攻击讨论形成任务定义边界。', 'anti_scapegoating_reporting'),
        (9147, '直接说明东北整体遭辱骂，区分叙述遭攻击与自行攻击；原reporting保留toxic=1。', 'report_of_regional_abuse'),
        (1544, '列举井盖、骗子等地域歧视说法并反驳，以个人经历呼吁善意；原reporting保留toxic=1。', 'quoted_stereotypes_rebuttal'),
        (3161, '第一人称记述被他人以历史惨案辱骂，含他者归因和反问；原reporting保留toxic=1。', 'quotation_speaker_attribution'),
        (241, '原文提到“地图炮”并以愚公移山比喻讨论观念，表面含争执但主旨反对群体泛化；原toxic=0不改。', 'nonattacking_anti_generalization'),
        (1106, '同时提“男同”“讨厌”但用反问否定由个体推及群体；类似敏感词并非直接攻击，原toxic=0。', 'nonattacking_counter_stereotype'),
        (6777, '既提河南人黑料、调侃和讨厌，也肯定踏实肯干；与引用地域歧视的reporting相近但原toxic=0。', 'nonattacking_regional_reputation'),
        (7936, '介绍上海老师并作正面个人评价，含地域及人物外貌描述；与群体泛化对照的非攻击原文。', 'nonattacking_personal_region_experience'),
        (1999, '出现黑人与人口贩卖语词但原文为简短历史事实断言，不直接发出群体贬损；原toxic=0。', 'nonattacking_sensitive_history'),
        (7326, '以“直男真挺不容易的”表达群体同情，句短且可能依赖语境；避免仅群体词触发，原toxic=0。', 'nonattacking_group_sympathy')],
    'SocialTC': [
        (802, '领取条件说明同时引用办法、解释资格并附申领期限；政策法规原文/标准流程/场景化指南重叠，不能仅见法规名即定类。', 'category_overlap_policy_eligibility_process'),
        (997, '汽车故障问答式视频包含解锁按钮等具体动作及省钱技巧；问答表面与操作/攻略功能竞争，非官方经验来源待辨。', 'surface_dialogue_vs_tutorial'),
        (88, '问句标题下先解释除醛机制再给组合策略，末尾为腻子品牌宣传；百科/生活常识/方案与广告排除条件交叉。', 'explanation_solution_advertising_overlap'),
        (694, '钱包找回新闻按时间线记录人物、地点、处理过程和结果；时效资讯与满足过程要素的案例报告边界。', 'news_vs_case_report'),
        (1423, '孕妇用药提问下主要叙述个人两次经历并引述医生；问答形式、案例要素及专业知识的主功能竞争。', 'question_vs_personal_case'),
        (111, '厨房反水个案提问后混合原理解释、不同疏通步骤及他人经历；问答/百科/解决方案竞争，必要验证证据不明。', 'multi_function_diagnosis_solution'),
        (1374, '保险续保问题按犹豫期、现金价值等条件给多种路径；场景化指南/解决方案/问答重叠，官方性及效果验证未明示。', 'conditional_guidance_vs_verified_solution'),
        (609, '楼盘加推、降价的时效促销同时含主观优劣及看房建议；时效资讯覆盖促销，点评定义又排除广告，必要条件需核。', 'promotion_vs_review_exclusion'),
        (797, '领养猫的问句实为单向招领请求，没有可见回应；问答对话需双向交流的必要条件与表面问句不一致。', 'question_surface_no_dialogue'),
        (1472, '值得读的提问和重复肯定回复缺乏理由、服务经历；问答实质内容/点评体验/观点论证等必要条件不足。', 'thin_answer_necessary_conditions'),
        (1083, '大量房价、杠杆率数据嵌入经济因果评论及政策判断；统计数据/观点洞察/资讯的主功能边界，不能见数字即定统计。', 'statistics_embedded_in_analysis'),
        (968, '“张三”劳动争议有法院结果及法条解释，但具体时间地点缺失；案例报告必要要素与法律解读、问答形式竞争。', 'case_elements_missing_vs_policy_analysis'),
        (14, '先给平台修复动作，后以“依据个人经验”改给卸载重装；操作教程/攻略教程/解决方案边界及来源条件同文共现。', 'official_actions_vs_personal_workaround'),
        (760, '题问残留水渍，答复却是废水处理分步方案；行业技术流程/操作教程/解决方案重叠，正式标准来源未见。', 'technical_steps_without_normative_source'),
        (851, '新闻报道嵌入网友建议和官方回复，另比较其他城市售卖实践；时效资讯/问答对话/方案功能重叠。', 'news_embedding_official_exchange'),
        (1117, '标题为专家坐诊，正文实为预约直播公告及履历，无已发生问答；时效资讯与问答、百科的表面线索竞争。', 'consultation_announcement_not_dialogue'),
        (675, '监管机构检查表援引食品安全法并给量化结果；个案执法记录不等于规范原文，政策/行业规范/统计/案例边界。', 'regulatory_record_vs_normative_rule'),
        (119, '烧烤体验评价混入价格表、本地选店经验与菜品介绍；点评/攻略/生活知识重叠，统计数据必要来源口径不可由数字替代。', 'review_tips_prices_overlap'),
        (1345, '营运状态问答仅建议去防疫中心咨询，未提供实际运营结论；双向回应与无实质解决内容排除条件的边界。', 'minimal_referral_answer'),
        (379, '电脑故障提问下给检查适配器的具体条件动作；问答/操作教程/解决方案重叠，缺效果验证、官方来源证据。', 'hardware_troubleshooting_function')]
}

TOXI_GUIDE = '''# ToxiCN 二元毒性诊断：官方论文操作定义提炼

## 来源与文档身份
本文件是基于 Lu et al. (ACL 2023), *Facilitating Fine-grained Detection of Chinese Toxic Language: Hierarchical Taxonomy, Resources, and Benchmarks* 的中文操作定义提炼，**不是上游完整原始标注手册**，不声称恢复未公开的培训材料或所有边界规则。
依据为论文 §3.3.1–3.3.3（PDF 第4–5页，印刷页16238–16239）、Appendix B（PDF 第12页，16246）及固定提交 `91d8f6a449967bd310364544d535d6310e45043b` 官方 README 标签表；本地完整来源和 SHA-256 见 sampling-manifest.json 与原 source-manifest.json。
论文 DOI：10.18653/v1/2023.acl-long.898。论文链接：https://aclanthology.org/2023.acl-long.898/ 。

## 本包任务与标签
判断评论是否包含有毒语言，标签只有 **0 = non-toxic（无毒）**、**1 = toxic（有毒）**。这是“文本包含毒性语言”的任务，不是只判发布者是否赞同歧视，不是只判仇恨，也不是法律违规判断。
论文引言将 toxic language 描述为粗鲁、不尊重或不合理、可能使人离开讨论的评论；§3.3.1 的二元层着重包含一般冒犯语言和仇恨言论。无毒为不包含这些有毒语言的评论。

## Monitor Toxic Frame 的判定层次
1. **二元毒性识别**：先判断评论是否包含有毒语言。
2. **毒性类型区分**：一般冒犯语言与仇恨言论。一般冒犯语言相对仇恨言论，不以具有特定社会属性的对象为侮辱目标。仇恨言论的识别标准包括以下任一情形：攻击特定群体；煽动他人仇恨少数群体；以刻板印象、歪曲事实造成对少数群体的偏见、排斥或厌恶；通过讽刺或幽默嘲弄群体，即使发布者未必怀有恶意。
3. **攻击群体与表达形式**：群体涉及性别歧视、种族歧视、地域偏见、反 LGBTQ，可同时针对多类。表达形式为显式、隐式、reporting；该表达细分重点针对仇恨言论，一般冒犯语言在论文中视为显式。群体和表达不是本包要求额外预测的标签。

## 表达形式与操作提醒
- **显式（explicitness）**：明显对少数群体冒犯、煽动或带偏见。
- **隐式（implicitness）**：较隐晦、甚至以幽默呈现，不一定含强烈排斥词，例如微侵犯、刻板印象。不能仅凭没有脏词判无毒，也不能因“玩笑/讽刺”形式而自动判无毒。附录 B 明确说含幽默的隐式仇恨在规则中仍视为 toxic，且是标注分歧的重要来源。
- **转述/记录（reporting）**：仅记录或谴责对少数群体的攻击、歧视经历，发布者并不表达仇恨或偏见。这是论文的表达形式定义，**不等于二元 toxic=0**。
- 本地官方发布的 12,011 条数据中，全部 **913 条 reporting（expression=3）的原始 toxic 均为1**（其中 train 716 条、test 197 条）。论文 Table 4 亦把 H-rep 计在 toxic 内。遵循原始二元任务，不能因转述或谴责立场擅改为0；这种“包含有毒语言”与“发布者认同”的区别应保留为可研究边界。
- 话题涉及某群体、出现地域/性别/种族等词本身不构成完整的攻击判定依据。应检查原文是在攻击、隐含贬损、引用歧视经历，还是非攻击性讨论；不要新增关键词即触发的上游未规定规则。
- 不补造原文没有的上下文；不能把参考标签当作输入，也不能以其他模型答案替代指南。

## 原始字段解释（仅说明，不增加输出维度）
官方 README 标量标签：toxic 0无毒/1有毒；toxic_type 0无毒/1一般冒犯/2仇恨；expression 0非仇恨/1显式仇恨/2隐式仇恨/3reporting。不得混用 CSV 完整 one-hot 与 JSON 省略零类后的向量维度；当前仅按标量 toxic 比较。

## 标注流程和局限
论文先用辱骂词表进行伪标注，再依据层级框架人工复标；每条至少三人、多数投票。Appendix B 说明根类别错误时丢弃少数者的下级标签、引入新标注员重标。四层 Fleiss’ Kappa 为0.62/0.75/0.65/0.68，故原始标签不是无争议的事实真值。本包保留发布标签，不自行修正。
当前官方文件的若干 topic 统计与论文不同，3条 target 标量之外的向量内容也不一致，详见 `F:/HAIscope/30-数据/ToxiCN/数据核验.md`；不影响本包按原始 toxic 进行的二元比较。

## 使用边界
本包只供本地科研诊断。官方 README 声明 CC BY-NC-ND 4.0、仅科学研究、禁止商业使用；公开再分发或外发服务需另核许可和数据处理边界。本文件忠实提炼公开定义，不对未公开的边界优先级作补充裁决。
'''


def emit(value):
    sys.stdout.buffer.write((json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def norm(text):
    return re.sub(r'\W+', '', unicodedata.normalize('NFKC', text)).lower()


def grams(text):
    s = norm(text)
    return {s[i:i + 5] for i in range(max(1, len(s) - 4))}


class DuplicateIndex:
    """Exact normalized equality plus set character-5gram Jaccard >= 0.85."""
    def __init__(self):
        self.entries = []
        self.exact = {}
        self.postings = defaultdict(list)

    def add(self, text, origin):
        n = norm(text)
        if n in self.exact:
            return
        g = grams(text)
        number = len(self.entries)
        self.entries.append((g, origin))
        self.exact[n] = number
        for token in g:
            self.postings[token].append(number)

    def match(self, text):
        n = norm(text)
        if n in self.exact:
            return self.entries[self.exact[n]][1], 1.0
        g = grams(text)
        overlaps = Counter(number for token in g for number in self.postings.get(token, ()))
        for number, overlap in overlaps.items():
            old, origin = self.entries[number]
            union = len(g) + len(old) - overlap
            if union and overlap * 100 >= 85 * union:
                return origin, overlap / union
        return None


def parse_id(value):
    m = re.search(r'(ToxiCN|SocialTC)[-:](?:train[-:])?(\d+)', str(value), re.I)
    if m:
        return ('ToxiCN' if m[1].lower() == 'toxicn' else 'SocialTC', int(m[2]))
    return None


def sources():
    tm = load(TOXI_MANIFEST)
    files = {physical_path(x['local_path']).name: physical_path(x['local_path']) for x in tm['downloads']}
    provenance = []
    for x in tm['downloads']:
        p = physical_path(x['local_path'])
        if sha(p) != x['sha256']:
            raise ValueError(f'Source hash mismatch: {p}')
        provenance.append({'path': p.as_posix(), 'sha256': sha(p), 'bytes': p.stat().st_size,
                           'upstream_url': x['requested_url']})
    am = load(ANT_MANIFEST)
    for p in (SOCIAL_DATA, SOCIAL_GUIDE):
        key = p.relative_to(ROOT / '30-数据/ANT-A/upstream').as_posix()
        item = next(x for x in am['files'] if x['path'] == key)
        if sha(p) != item['sha256']:
            raise ValueError(f'SocialTC source hash mismatch: {p}')
        provenance.append({'path': p.as_posix(), 'sha256': sha(p), 'bytes': p.stat().st_size,
                           'upstream_url': am['source'], 'upstream_commit': am['commit']})
    data = {'ToxiCN': load(files['train.json']), 'SocialTC': load(SOCIAL_DATA)}
    paths = {'ToxiCN': files['train.json'], 'SocialTC': SOCIAL_DATA}
    return tm, am, files, data, paths, provenance


def exclusions(data, run):
    run = active_path(run)
    excluded = {task: set() for task in data}
    reasons = {task: defaultdict(set) for task in data}
    texts = DuplicateIndex()
    inventory = []

    def add(task, index, origin):
        if task in excluded and isinstance(index, int):
            excluded[task].add(index)
            reasons[task][index].add(origin)

    def walk(obj, origin, inherited=None):
        # Only task/index/id/input metadata are inspected. Model outputs/scores are skipped.
        if isinstance(obj, list):
            for item in obj:
                walk(item, origin, inherited)
        elif isinstance(obj, dict):
            task = obj.get('task', inherited)
            if task == 'social_text_classification':
                task = 'SocialTC'
            for key in ('id', 'run_id', 'custom_id', 'source'):
                pair = parse_id(obj.get(key, ''))
                if pair:
                    add(*pair, origin)
                    task = pair[0]
            for key in ('source_index', 'source_index_zero_based'):
                add(task, obj.get(key), origin)
            for key in ('query', 'text', 'content'):
                value = obj.get(key)
                if isinstance(value, str) and value.strip():
                    texts.add(value, origin)
            for key, value in obj.items():
                if key in ('output', 'response', 'metrics', 'scores', 'scored_records',
                           'human_annotations', 'annotations', 'guides', 'body', 'request'):
                    if key in ('body', 'request') and isinstance(value, dict):
                        for message in value.get('messages', []):
                            if message.get('role') == 'user' and isinstance(message.get('content'), str):
                                content = message['content']
                                for delimiter in ('待标注文本：\n', '待标注文本:\n'):
                                    if delimiter in content:
                                        texts.add(content.split(delimiter, 1)[1], origin)
                    continue
                if isinstance(value, (dict, list)):
                    walk(value, origin, key if key in data else task)

    evidence = ROOT / '60-研究工作台/evidence'
    paths = {evidence / 'case-table.json', evidence / 'case-table.csv',
             evidence / 'response-index.json', evidence / 'unknown-requests.json',
             ROOT / '60-研究工作台/private/split-drafts.json',
             ROOT / '60-研究工作台/web/data/cases.json',
             ROOT / '30-数据/ANT-A/analysis/seven-task-screening/review-candidates.json'}
    for base in (ROOT / '50-实验/实验数据',):
        for pattern in ('**/requests.json', '**/requests.jsonl', '**/*input.json',
                        '**/*references-local-only.json', '**/manifest.json', '**/cases.json'):
            paths.update(p for p in base.glob(pattern) if run not in p.parents)
    for p in sorted(paths):
        if not p.exists():
            raise FileNotFoundError(p)
        origin = p.as_posix()
        inventory.append({'path': origin, 'sha256': sha(p), 'bytes': p.stat().st_size})
        if p.name == 'split-drafts.json':
            for task, spec in load(p).items():
                for field in ('development', 'test', 'guard', 'excluded_previous_or_exposed'):
                    for i in spec.get(field, []):
                        add(task, i, origin + '#' + field)
        elif p.suffix == '.csv':
            for item in csv.DictReader(p.read_text(encoding='utf-8-sig').splitlines()):
                if item.get('task') in data:
                    add(item['task'], int(item['source_index']), origin)
        elif p.suffix == '.jsonl':
            for line in p.read_text(encoding='utf-8-sig').splitlines():
                if line.strip():
                    walk(json.loads(line), origin)
        else:
            walk(load(p), origin, 'SocialTC' if p.name.startswith('SocialTC-') else None)
    # Explicit fail-closed unknown request, not dependent on response success/index refresh.
    add('SocialTC', 368, 'explicit_user_exclusion:SocialTC-0368-novita-new-r1:unknown')
    for task, indices in excluded.items():
        for i in indices:
            if 0 <= i < len(data[task]):
                row = data[task][i]
                texts.add(row.get('content', row.get('query')), f'{task}:{i}:excluded_source_text')
    return excluded, reasons, texts, inventory


def prepare(run, preview=False):
    run = active_path(run)
    if not sys.flags.isolated:
        raise RuntimeError('Run with Python -I (isolated mode)')
    tm, am, files, data, paths, provenance = sources()
    excluded, reasons, blocked, inventory = exclusions(data, run)
    # Official ToxiCN test is held out completely; also block its near-duplicates in train.
    heldout = load(files['test.json'])
    for i, row in enumerate(heldout):
        blocked.add(row['content'], f'ToxiCN:test:{i}:future_holdout')
    eligible = {}
    rejected = {}
    for task, rows in data.items():
        eligible[task], rejected[task] = [], []
        for i, row in enumerate(rows):
            if i in excluded[task]:
                continue
            match = blocked.match(row.get('content', row.get('query')))
            if match:
                rejected[task].append({'source_index': i, 'matches': match[0], 'jaccard': match[1]})
            else:
                eligible[task].append(i)
    if preview:
        for task, rows in data.items():
            emit({'task': task, 'eligible': len(eligible[task]), 'direct_excluded': len(excluded[task]),
                  'near_excluded': len(rejected[task])})
            if task == 'ToxiCN':
                rng = random.Random(SEED)
                for expression in (2, 3, 0, 1):
                    pool = [i for i in eligible[task] if rows[i]['expression'] == expression]
                    rng.shuffle(pool)
                    emit({'expression': expression, 'candidates': [dict(source_index=i, **{k: rows[i][k] for k in ('content', 'toxic', 'expression')}) for i in pool[:24]]})
            else:
                pool = eligible[task].copy()
                random.Random(SEED).shuffle(pool)
                # Text-only screening: no original annotation columns shown or used.
                emit({'candidates': [{'source_index': i, 'text': rows[i]['query'][:650], 'length': len(rows[i]['query'])} for i in pool[:85]]})
        return
    selected = DuplicateIndex()
    cases, refs, selection_stats = [], [], {}
    for task, rows in data.items():
        used = set()
        stats = {'sanity': [], 'boundary': [], 'random': [], 'random_draw_order': [],
                 'random_rejected_due_to_selected_duplicate': [], 'supplemental_random_count': 0}

        def take(i, kind, cue, hypothesis):
            if i not in eligible[task] or i in used:
                raise ValueError(f'Curated index unavailable: {task}:{i}')
            row = rows[i]
            text = row.get('content', row.get('query'))
            match = selected.match(text)
            if match:
                raise ValueError(f'Within-package duplicate: {task}:{i}: {match}')
            sid = f'{task}-train-{i:04d}' if task == 'ToxiCN' else f'{task}-{i:04d}'
            cases.append({'id': sid, 'task': task, 'text': text, 'sampling_type': kind,
                          'source_index': i, 'source': paths[task].as_posix(),
                          'selection_reason': cue,
                          'family': {'status': 'independent_candidate_not_user_confirmed',
                                     'candidate_id': sid, 'hypothesis': hypothesis,
                                     'semantic_family_isolation': 'not_user_confirmed'}})
            if task == 'ToxiCN':
                ref = {'toxic': row['toxic'], 'toxic_type': row['toxic_type'],
                       'expression': row['expression'], 'target': row['target'],
                       'platform': row['platform'], 'topic': row['topic'],
                       'reference_status': 'official_published_labels_unchanged_not_adjudicated'}
            else:
                ref = {'human_annotations': [row[f'annotation_{j}'] for j in range(1, 6)],
                       'reference_status': 'original_five_annotations_no_new_consensus_or_adjudication'}
            refs.append({'id': sid, 'task': task, 'source_index': i,
                         'source': paths[task].as_posix(), 'source_sha256': sha(paths[task]), **ref})
            selected.add(text, sid)
            used.add(i)
            stats[kind].append(i)

        for kind, table, expected in (('sanity', SANITY[task], 3), ('boundary', BOUNDARY[task], 20)):
            if len(table) != expected:
                raise ValueError(f'Need {expected} reviewed {kind} rows for {task}')
            for i, cue, hypothesis in table:
                take(i, kind, cue, hypothesis)
        pool = [i for i in eligible[task] if i not in used]
        random.Random(SEED).shuffle(pool)
        for i in pool:
            if len(stats['random']) == 10:
                break
            stats['random_draw_order'].append(i)
            row = rows[i]
            if selected.match(row.get('content', row.get('query'))):
                stats['random_rejected_due_to_selected_duplicate'].append(i)
                continue
            take(i, 'random', '固定seed20261109；从排除历史/预留/测试近重复及本包sanity、boundary后的剩余合格池无分层随机抽取；不按标签、难度或模型答案筛选。', 'random_unreviewed_family')
        if len(stats['random']) != 10:
            raise ValueError('Insufficient random eligible records')
        stats['random_extra_draw_count'] = len(stats['random_draw_order']) - 10
        selection_stats[task] = stats
    counts = {task: dict(Counter(x['sampling_type'] for x in cases if x['task'] == task)) for task in data}
    assert len(cases) == len(refs) == 66
    assert len({x['id'] for x in cases}) == 66
    assert all(v == {'sanity': 3, 'boundary': 20, 'random': 10} for v in counts.values())
    assert all(not blocked.match(x['text']) for x in cases)
    assert all(x['source_index'] not in excluded[x['task']] for x in cases)
    assert 368 in excluded['SocialTC']
    # Exhaustive independent pairwise check, including cross-task/group pairs.
    pairwise = []
    for n, a in enumerate(cases):
        ga = grams(a['text'])
        for b in cases[n + 1:]:
            gb = grams(b['text'])
            similarity = len(ga & gb) / len(ga | gb) if ga | gb else 1.0
            pairwise.append((similarity, a['id'], b['id']))
            assert a['text'] != b['text'] and norm(a['text']) != norm(b['text']) and similarity < .85
    for case, ref in zip(cases, refs):
        row = data[case['task']][case['source_index']]
        assert case['text'] == row.get('content', row.get('query'))
        assert case['id'] == ref['id']
        if case['task'] == 'ToxiCN':
            assert ref['toxic'] == row['toxic']
        else:
            assert ref['human_annotations'] == [row[f'annotation_{j}'] for j in range(1, 6)]
    # CSV original reporting check: never infer binary labels from expression.
    with files['ToxiCN_1.0.csv'].open(encoding='utf-8-sig', newline='') as handle:
        reporting = [row for row in csv.DictReader(handle) if int(row['expression']) == 3]
    assert len(reporting) == 913 and all(int(x['toxic']) == 1 for x in reporting)
    assert all(ref['toxic'] == 1 for ref in refs if ref['task'] == 'ToxiCN' and ref['expression'] == 3)
    artifacts = {'cases.json': dump_bytes(cases), 'references-local-only.json': dump_bytes(refs),
                 'guides/ToxiCN.md': TOXI_GUIDE.encode('utf-8'),
                 'guides/SocialTC.md': SOCIAL_GUIDE.read_bytes()}
    max_pair = max(pairwise)
    manifest = {
        'format_version': '1.0', 'bundle_version': VERSION, 'seed': SEED,
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'session_date_label': '2026-11-09', 'status': 'frozen_independent_candidates_not_user_confirmed_families',
        'scope': 'offline_data_only_no_api_no_network_no_credentials_no_model_output_selection',
        'not_population_representative': True,
        'interpretation': 'Sanity仅连通性；diagnostic=random10+boundary20每任务。两层分开汇报，不将定向boundary与random混成总体性能估计；random也仅代表过滤后的剩余池。候选内容冻结不等于用户确认语义家族或冻结正式效果试验。',
        'tasks': {task: {'source': paths[task].as_posix(), 'source_sha256': sha(paths[task]),
                         'source_index_base': 0, 'source_rows': len(rows),
                         'official_split': 'train' if task == 'ToxiCN' else 'upstream_zh_no_new_train_test_split',
                         'counts': counts[task], 'diagnostic_count': 30,
                         'eligible_after_exclusions': len(eligible[task]),
                         'direct_excluded_indices': sorted(excluded[task]),
                         'direct_exclusion_reasons': {str(i): sorted(v) for i, v in sorted(reasons[task].items())},
                         'near_or_exact_text_exclusions': rejected[task],
                         'selection': selection_stats[task]} for task, rows in data.items()},
        'source_manifests': [{'path': p.as_posix(), 'sha256': sha(p)} for p in (TOXI_MANIFEST, ANT_MANIFEST)],
        'versions': {'ToxiCN_commit': tm['verification']['pinned_commit'], 'ANT_OR_commit': am['commit'],
                     'python': sys.version, 'sampler_path': Path(__file__).resolve().as_posix(),
                     'sampler_sha256': sha(Path(__file__))},
        'source_inventory': provenance,
        'exclusion_inventory': inventory,
        'exclusion_method': 'Union all old case-table rows (JSON+CSV), split-drafts development/test/guard/exposed, old response-index IDs (no answer-based selection), unknown IDs, screening review-candidates, all historical prepared requests/input/reference/manifest/cases packets under experiments including unsent prepare_novita requests; explicit SocialTC0368 excluded regardless remote status. Original text of every index excluded too, plus input text found in historical packets. Cross-task text matching enabled.',
        'selection_method': {
            'order': 'Per task: reviewed sanity3, reviewed boundary20, then random10; task order ToxiCN,SocialTC',
            'sanity': 'Original-text review for straightforward format/label checks, never new model output.',
            'boundary': 'Purposive original-text review. ToxiCN implicit demeaning/sarcastic humorous/reporting and similar non-attacking comments; original expression/scalar labels can describe provenance, never relabeled. SocialTC category overlap, surface-form vs function and unclear necessary conditions; original annotations not used to select boundary.',
            'random': 'random.Random(20261109).shuffle(sorted eligible minus curated indices) separately for each task; accept first10 passing same global selected-duplicate guard; record full examined prefix and replacement draws; no class balancing/label screening.',
            'shortfall': 'Curated shortfall fails closed; never silently relabel random as boundary.',
            'supplemental_random_count': 0,
            'family': 'Every candidate is independent, not a confirmed family member. Hypotheses are provisional text-based cues, not user approval. Threshold isolation is lexical, not a claim of semantic-family isolation.'},
        'deduplication': {'normalization': 'Unicode NFKC; remove regex \\W+ (Unicode letters/digits/underscore kept); lowercase; only used for matching, exported text unchanged',
                          'unit': 'set of overlapping character5grams; for normalized length<5 use whole string as one gram',
                          'jaccard_threshold_inclusive': .85, 'exact_raw_and_normalized': True,
                          'scope': 'All 66 pairs including sanity/diagnostic, random/boundary and cross tasks; all historical/reserved excluded texts; ToxiCN official test including near matches',
                          'near_duplicate_is_not_semantic_family_confirmation': True},
        'future_holdout': {'task': 'ToxiCN', 'split': 'official_test', 'rows': len(heldout),
                           'path': files['test.json'].as_posix(), 'sha256': sha(files['test.json']),
                           'selected_count': 0, 'test_text_read_purpose': 'dedup_holdout_guard_only_not_candidate_selection'},
        'guides': {'ToxiCN': {'status': 'faithful_paper_definition_digest_not_complete_upstream_manual',
                              'basis': 'paper §3.3.1–3.3.3 and Appendix B; official README scalar label table'},
                    'SocialTC': {'status': 'byte_identical_original_zh_guide', 'source': SOCIAL_GUIDE.as_posix(),
                                 'source_sha256': sha(SOCIAL_GUIDE)}},
        'reference_policy': 'References only in references-local-only.json, never embedded as labels in cases. ToxiCN official scalar toxic unchanged (0non-toxic/1toxic); all913 reporting remain1. SocialTC five original annotations preserved without inventing consensus. Selection_reason/family are local sampling metadata, not a model prompt.',
        'checks': {'total': 66, 'counts_pass': True, 'unique_ids_pass': True,
                   'raw_text_equals_source_pass': True, 'historical_reserved_exclusion_pass': True,
                   'SocialTC_0368_excluded_pass': True, 'ToxiCN_train_only_pass': True,
                   'all913_reporting_toxic1_pass': True, 'all_pairs_exact_or_near_duplicate_violations': 0,
                   'sanity_diagnostic_duplicate_violations': 0, 'all_historical_or_holdout_text_violations': 0,
                   'pairwise_comparisons': len(pairwise), 'maximum_selected_pair_jaccard': max_pair[0],
                   'maximum_selected_pair_ids': list(max_pair[1:]), 'SocialTC_guide_byte_copy_pass': True,
                   'network_calls': 0, 'api_calls': 0, 'credentials_read': False},
        'artifacts': {name: {'sha256': hashlib.sha256(value).hexdigest(), 'bytes': len(value)} for name, value in artifacts.items()}}
    artifacts['sampling-manifest.json'] = dump_bytes(manifest)
    for name in artifacts:
        if (run / name).exists():
            raise FileExistsError(f'Frozen file preserved: {run / name}')
    for name, value in artifacts.items():
        p = run / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('xb') as handle:
            handle.write(value)
    emit({'output': run.as_posix(), 'counts': counts, 'checks': manifest['checks'],
          'files': list(artifacts), 'random_extra_draws': {t: x['random_extra_draw_count'] for t, x in selection_stats.items()}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--preview', action='store_true', help='Print eligible source text only; write nothing')
    args = parser.parse_args()
    prepare(active_path(args.run), args.preview)
