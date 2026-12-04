"""Prompt-only development comparison; original guides and references unchanged."""
import argparse,copy,hashlib,json
from pathlib import Path
import importlib.util

_baseline_spec = importlib.util.spec_from_file_location('dragon_text_baseline', Path(__file__).with_name('dragon_text_baseline.py'))
baseline = importlib.util.module_from_spec(_baseline_spec)
_baseline_spec.loader.exec_module(baseline)

# Central migration adapter; frozen records retain their original identity.
import importlib.util as _path_import
_path_spec = _path_import.spec_from_file_location('experiment_paths', Path(__file__).with_name('experiment_paths.py'))
_paths = _path_import.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)
active_path = _paths.active_path
physical_path = _paths.physical_path
run_identity = _paths.run_identity


ORIGINAL=baseline.RUN
RUN=Path('F:/HAIscope/50-实验/实验数据/2026-11-02-文字双任务-提示词V2-同样本对照')
baseline.RUN=RUN

SOCIAL='''请使用以下检查流程执行指南，不改变指南规定的15个类别及其含义：
1. 判断全文的主要内容和主要表达目的，结合标题、正文结构和来源；不要只因标题是问句、正文出现建议或作者是专家，就直接决定类别。
2. 在最相关的两个候选类别之间，核对核心定义、覆盖范围、边界说明和排除条件。正向特征符合，但排除条件成立时，不能仅凭关键词选择该类。
3. 检查“问答对话”时，核对是否有可辨认的提问与针对性回应、真实交流性质及上下文；标题问句不能单独证明双向交流，社区问答的实际内容也不能仅因只有一段回答就自动排除。
4. 区分知识介绍、经验攻略、操作步骤、观点分析、评价和解决方案时，以指南定义检查全文承担的功能；不要把含建议的文章一律当教程，也不要把专业来源一律当百科知识。
5. 若多个类别仍可成立，按指南选择全文最符合的一类，不新造优先规则。简短依据应指出使所选类比相邻候选更合适的原文证据；证据不足可在依据中明确边界未定，但仍按任务要求只选一个标签。
不要输出内部推理过程或分析步骤。只输出JSON：{"label":"指南中的类别名","依据":"一句简短、可核对的原文证据和边界说明"}。'''

MEDICAL='''请依据指南执行医疗实体抽取，额外检查抽取范围与嵌套关系。以下边界操作约定是本次提示词版本的补充，不是原始指南已经明确规定的全部内容：
1. 逐项核对原文中实际出现、且属于指南类型的实体；不要只抽最显眼的疾病，也不要凭医学常识补出原文没有的名称、标准化名称或隐含诊断。
2. 对病症选取原文中连续、语义完整且不过度扩张的表述。保留界定症状所必需的部位、否定等信息；不要机械地把构成一个症状表述的部位和症状拆成两个实体。非连续表达不拼接成原文不存在的字符串。
3. 遵守指南“不要加多余的程度副词”。保留必要症状语义，不为了凑长片段将无关背景、频率、程度和整句一并纳入实体。不能仅凭这句话确定全部复杂边界；存在疑点时在简短依据中说明。
4. 按指南核对嵌套规则：器官已包含在其他类型实体中时不重复抽器官；医院包含省市区县时按指南同时抽相应地域；科室、人名、医生姓氏按各自的不重复规则处理。独立出现的部位不能因为其他地方包含它就一概漏掉。
5. 药品成分名、通用名、商品名、品牌名按指南定义区分。不要只凭一个词看起来像药品就随意指定子类。
6. 同一实体文本与类型的重复项只列一次；不同的原文表达不擅自合并为同义词。输出前检查漏项、原文匹配、类别合法性和范围。
不要输出内部推理过程。只输出JSON：{"entities":[{"text":"原文实体","category":"指南中的实体类型"}],"依据":"一句简短、可核对的抽取边界说明"}。'''

def read(p):return json.loads(p.read_text('utf-8'))
def prepare():
    if (RUN/'manifest.json').exists():raise SystemExit('Existing V2 preserved; use validate/run/report.')
    RUN.mkdir(parents=True,exist_ok=True)
    original=read(ORIGINAL/'requests.json')
    revised=copy.deepcopy(original)
    for old,new in zip(original,revised):
        text=old['body']['messages'][1]['content'].split('待标注文本：\n',1)[1]
        new['body']['messages'][1]['content']=(SOCIAL if new['task']=='SocialTC' else MEDICAL)+'\n\n待标注文本：\n'+text
        assert new['body']['messages'][0]==old['body']['messages'][0]
    baseline.save(RUN/'requests.json',revised)
    baseline.save(RUN/'references-local-only.json',read(ORIGINAL/'references-local-only.json'))
    manifest=read(ORIGINAL/'manifest.json')
    manifest.update({'status':'prepared_not_called','prompt_version':'v2','comparison':'Same previously reviewed development samples; not held-out generalization evaluation','original_run':run_identity(ORIGINAL),'intervention':'SocialTC boundary-check procedure; MedEE boundary conventions and guideline execution checks; original guide unchanged','requests_sha256':hashlib.sha256((RUN/'requests.json').read_bytes()).hexdigest()})
    baseline.save(RUN/'manifest.json',manifest)
    (RUN/'SocialTC-提示词V2.md').write_text('# SocialTC 提示词 V2\n\n原始指南作为system消息原文发送；以下为user消息的执行要求，之后接原始样本文本。\n\n'+SOCIAL+'\n',encoding='utf-8')
    (RUN/'MedEE-提示词V2.md').write_text('# MedEE 提示词 V2\n\n原始指南不改。以下包含补充的边界操作约定，属于实验干预，不是指南原文，也未经专家裁决证明正确。\n\n'+MEDICAL+'\n',encoding='utf-8')
    (RUN/'README.md').write_text('''# 提示词V2：同样本开发对照

保留V1原始结果，另建请求和响应目录。两个任务各20条，每条两轮，共80次；模型、样本、原始指南、输出结构与提供商默认参数保持一致。只修改执行提示词。

SocialTC增加候选类别及排除条件检查。MedEE增加连续完整症状、必要语义和嵌套核对；其中部分是新增操作约定，应视为干预，不伪装为纯格式调整。

提示词依据此前结果形成，因此本次是开发集上的配对诊断，不能声称为未见样本提升，也不用于从两轮结果估计显著性。没有硬编码某条样本应选哪个人工标签；人类参考单独保存，不进入模型输入。

V1中存在五人完整答案各不相同的不可命中样本，仍保留并单独解释。未命中不直接代表错误；提示词优化不保证分数提升，可能改善或恶化不同情况。

调用前确认继续使用保存密钥的PowerShell窗口。模型费用单价尚未核实，固定最多80次新请求；未知请求不自动重试。当前只准备文件，不自动运行。

两个提示词Markdown文件可直接审阅。运行后试跑报告会列出V1和V2同样本的变化；原始数据、指南和V1响应不覆盖。
''',encoding='utf-8')
    print('V2 prepared: 80 requests; no inference calls. Original guides and V1 preserved.')

original_report=baseline.report
def report():
    original_report()
    old=read(ORIGINAL/'scored-records.json');new=read(RUN/'scored-records.json')
    oldmap={r['id']:r for r in old}
    lines=['','## V1与V2：同样本开发对照','','这是看过V1结果后修改的提示词，在同一批开发样本上比较。未证明泛化效果。','','| 任务 | 轮次 | V2已返回 | V1命中/20 | V2当前命中 | 未命中→命中 | 命中→未命中 |','| --- | --- | --- | --- | --- | --- | --- |']
    for task,*_ in baseline.TASKS:
        for repeat in [1,2]:
            previous=[r for r in old if r['task']==task and r['repeat']==repeat]
            current=[r for r in new if r['task']==task and r['repeat']==repeat]
            paired=[(oldmap[r['id']],r) for r in current if r['valid'] and oldmap[r['id']]['valid']]
            improve=sum(not a['hit2'] and b['hit2'] for a,b in paired)
            worsen=sum(a['hit2'] and not b['hit2'] for a,b in paired)
            lines.append(f'| {task} | {repeat} | {len(current)}/20 | {sum(r.get("hit2",False) for r in previous)} | {sum(r.get("hit2",False) for r in current)} | {improve} | {worsen} |')
    with (RUN/'试跑报告.md').open('a',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
baseline.report=report

def validate():
    baseline.validate()
    old=read(ORIGINAL/'requests.json');new=read(RUN/'requests.json')
    for a,b in zip(old,new):
        assert a['id']==b['id'] and a['body']['model']==b['body']['model']
        assert a['body']['messages'][0]==b['body']['messages'][0]
        assert a['body']['messages'][1]['content'].split('待标注文本：\n',1)[1]==b['body']['messages'][1]['content'].split('待标注文本：\n',1)[1]
        assert set(a['body'])==set(b['body'])
    assert read(ORIGINAL/'references-local-only.json')==read(RUN/'references-local-only.json')
    print('V1/V2 paired inputs, models, original guides, parameter fields and references verified. No inference calls.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','validate','run','report']);args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='validate':validate()
    elif args.command=='run':baseline.run()
    else:report()
