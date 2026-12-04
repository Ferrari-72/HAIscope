# HAIscope

HAIscope 是一个人监督的多模型标注与指南修订研究项目。它将共同错误、边界反馈、候选规则、定向复测和版本交付连接为可审计的流程。

项目进展及 W2 重复标注复核见 [机制验证进展报告](HAIscope%20机制验证进展报告.md)。受控试点的主要证据为 SocialTC 基础网格、W2 阶段结果和 ToxiCN 停止分支。跨场景实测与真实政策修订仍在验证。

## 运行

在仓库根目录使用 Python 3.10 或更新版本查看本地 CLI。

```powershell
python -B "50-实验/实验数据/工具/haiscope.py" --help
```

从仓库根目录运行定向核查的离线测试。

```powershell
python -m pip install -r requirements.txt
Set-Location "50-实验/实验数据/pilot-2026-12-iav"
$env:PYTHONPATH = "code"
python -B -X utf8 -m unittest discover -s code/tests -p test_iav.py -q
```

- [本地 CLI 使用说明](40-系统规划/09-HAIscope-CLI使用说明.md)
- [机制设计](docs/superpowers/specs/2026-12-02-haiscope-mechanism-design.md)
- [受控试点代码](50-实验/实验数据/pilot-2026-12-iav/code)
- [阶段结果和复算摘要](50-实验/实验数据/pilot-2026-12-iav/results)

公开工作区包含项目代码、试点实现、设计与汇总表。汇总表中部分运行证据指向本地工作库。逐样本语料、参考标签、原始模型响应、审阅记录与本地配置在实验工作库保存。完整结果复算需取得相同的冻结输入和响应。

部分集成测试依赖实验工作库的冻结指南和规则表。取得这些输入后，可将测试命令中的文件过滤条件去掉，运行完整测试套件。

SocialTC 来自 [ANT-A](https://github.com/Krueske/ANT-OR)，数据发布见 [ANT-A Benchmark](https://huggingface.co/datasets/xiapk7/ANT-A-Benchmark)。ToxiCN 见[作者仓库](https://github.com/DUT-lujunyu/ToxiCN)。获取和使用这些数据时请遵循上游条款。
