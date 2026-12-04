from pathlib import Path
import json,collections

# Central migration adapter; frozen records retain their original identity.
import importlib.util as _path_import
_path_spec = _path_import.spec_from_file_location('experiment_paths', Path(__file__).with_name('experiment_paths.py'))
_paths = _path_import.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)
active_path = _paths.active_path
physical_path = _paths.physical_path
run_identity = _paths.run_identity


def main():
    root=Path('F:/HAIscope/50-实验/实验数据/2026-11-02-文字双任务-20条两轮')
    records=json.loads((root/'scored-records.json').read_text('utf-8'))
    requests=json.loads((root/'requests.json').read_text('utf-8'))
    refs={(r['task'],r['source_index']):r['human_annotations'] for r in json.loads((root/'references-local-only.json').read_text('utf-8'))}
    out=root/'案例审查';out.mkdir(exist_ok=True)
    def canon(task,a):return a if task=='SocialTC' else tuple(sorted(set((e['text'],e['category']) for e in a)))
    def show(a):
        if isinstance(a,str):return a
        return '；'.join(e['text']+'【'+e['category']+'】' for e in a) or '空集合'
    pairs=collections.defaultdict(list)
    for r in records:pairs[(r['task'],r['source_index'])].append(r)
    index=['# 两轮均未命中的案例','','未命中不等于标错。每页含原文、两轮答案、五人标签；参考答案互不重复的样本单独标记。','']
    impossible={};stats={}
    for task in ['SocialTC','MedEE']:
        impossible[task]=[i for (t,i),a in refs.items() if t==task and max(collections.Counter(canon(t,x) for x in a).values())<2]
        complete=[a for (t,i),a in pairs.items() if t==task and len(a)==2 and all(x['valid'] for x in a)]
        stats[task]={'same_labels':sum(a[0]['canonical_prediction']==a[1]['canonical_prediction'] for a in complete),'both_nonmatch':sum(all(not x['hit2'] for x in a) for a in complete),'impossible_indices':impossible[task]}
    for (task,i),a in sorted(pairs.items()):
        if len(a)!=2 or not all(r.get('valid') and not r.get('hit2') for r in a):continue
        q=next(r for r in requests if r['task']==task and r['source_index']==i)
        humans=refs[(task,i)]
        impossible_here=i in impossible[task]
        name=f'{task}-{i:04d}.md'
        lines=[f'# {task}-{i:04d}','','状态：两轮均未命中，尚未经独立裁决。','']
        if impossible_here:lines+=['**五人的完整答案互不重复，本条在当前指标下无法被任何模型命中。不得当作模型错误证据。**','']
        lines+=['## 原始文本','',q['body']['messages'][1]['content'].split('待标注文本：\n',1)[1],'','## 模型输出','']
        for r in sorted(a,key=lambda x:x['repeat']):
            pred=r['prediction'];value=pred['label'] if task=='SocialTC' else pred['entities']
            lines += [f'### 第 {r["repeat"]} 轮','',show(value),'','简短依据：'+str(pred.get('依据','未提供')), '',f'完整答案支持人数：{r["human_support"]}。','']
        lines+=['## 五名标注者','']+[f'- 人{n}：{show(h)}' for n,h in enumerate(humans,1)]
        lines+=['','## 审查问题','','这项差异来自明确规则执行、规则边界、抽取粒度、参考漏标，还是合理多解？在核对条款前不修改标签或手册。','']
        (out/name).write_text('\n'.join(lines),encoding='utf-8')
        index.append(f'- [{task}-{i:04d}]({name})'+('：指标不可命中' if impossible_here else '：待裁决'))
    (out/'README.md').write_text('\n'.join(index)+'\n',encoding='utf-8')
    save={'impossible_indices':impossible,'paired_stats':stats}
    (root/'review-summary.json').write_text(json.dumps(save,ensure_ascii=False,indent=2),encoding='utf-8')
    (root/'结果解读.md').write_text('''# 双文字任务：结果解读

    数据来源：本目录80次已保存响应。40条不同样本，每条两次独立请求；不是80条不同样本。请求与返回标识均为DragonAPI的gpt-6.1-sol，不单独证明上游模型身份。本次只离线分析。

    ## 完整性与结果

    80/80次已保存，格式均有效。SocialTC两轮分别12/20、12/20命中（各60%）；MedEE分别6/20、5/20命中（30%、25%）。命中指完整输出与至少两名人工一致，不等于独立裁决正确率。

    SocialTC两轮标签相同19/20，8条两轮均未命中。MedEE实体集合相同15/20，14条两轮均未命中。重复未命中不等于已证明系统性能力不足，只表明这些分歧在本次两次调用中持续存在。

    ## 指标可达性

    SocialTC索引1353的五个标签互不相同；MedEE索引1282、1358的五份归一化实体集合互不相同。当前指标要求至少两人完整支持，因此这些样本任何输出都无法命中。

    原始20条分母结果仍保留，不悄悄剔除。补充查看可命中子集：SocialTC每轮12/19；MedEE第一轮6/18、第二轮5/18。这是诊断指标，不替代原始结果，也不能直接与论文比较。

    ## 具体观察：先记录冲突，不急着改规则

    ### SocialTC-1044：问答形式与解决问题的功能

    文本标题问新猫打架后躲藏怎么办，正文解释原因并给出步骤。模型两轮均选问答对话；人工为生活常识、解决方案、攻略教程、解决方案、解决方案。

    指南要求问答对话包含真实交流和双向内容，也将社区问答列入范围。这里需要澄清：标题与正文的问答结构，是否足以成立交流记录；还是应优先根据正文功能分类。不能只依据三人选择解决方案直接判模型错。

    ### SocialTC-1446：相同的问答选择，在另一案例复现

    洗发水推荐问题附带成分、宣传和备案讨论。模型两轮选问答对话；人工为观点洞察、观点洞察、生活常识、攻略教程、攻略教程。

    这与1044共同提示一种可审查的竞争解释：按问答形式判断，还是按内容功能判断。尚未裁决归组是否成立；可用于系统的问题组织设计。

    ### SocialTC-1474：来源权威性与实操内容

    模型将医生介绍的食疗配方归百科知识；人工选攻略教程、时效资讯、生活常识、生活常识、攻略教程。模型依据强调专业医学来源，人工实际理由没有采集，不能声称他们一定按实用性判断。

    候选问题是专业来源和内容功能的优先关系。此例只是文本分类分析，不评价文中医疗说法的真实有效性。

    ### MedEE-0496：额外实体导致整条未命中

    模型两轮均抽睾丸疼痛、下坠感、附睾炎；四人只抽睾丸疼痛和附睾炎，一人将睾丸疼痛与下坠感合成较长片段。模型并非完全没有识别病症，而是输出集合与参考集合不同。需要核对独立症状是否应抽、如何切分。

    ### MedEE-0229：症状范围与部位拆分

    模型将小肚子与胀分别抽为器官和病症；三人保留小肚子有时候也有些胀，两人未抽这一症状。手册又要求不要加入多余程度副词，说明参考标签也需要审查。不能只按多数答案修改模型。

    ## 对下一步的含义

    SocialTC已出现可具体讨论的形式与功能、来源与内容冲突。MedEE存在抽取范围、漏抽/多抽和类型问题，不能只用一个完整命中率解释。当前结果支持继续逐例审查，不证明任何新交互方法有效，也不证明新模型比原论文差。

    优先审查以上案例，确定哪些可以由一条可复用原则处理；任何规则修改用开发样本形成，用未讨论的新样本测试，避免用本轮答案反复调参后仍将其当独立测试。

    ## 用量

    80次已返回响应合计输入290758、输出10026 tokens。单价没有核实，最终费用以平台账单为准。此前超时重发若在平台已计费，可能不包含在本地用量中。

    [22条反复未命中案例](案例审查/README.md)、[原始汇总](试跑报告.md)、[逐条评分](scored-records.json)。原始响应、参考和请求未修改。
    ''',encoding='utf-8')
    print('Saved result interpretation and',len(list(out.glob('*.md')))-1,'review cases; original responses unchanged.')


if __name__ == '__main__':
    main()
