# Task 17｜W2 阶段独立复算

本文件只核对 W2，不代表 Task 17 全部完成。完整 Table 1–7 全世界复算仍待 W1/W3 输入。

- 原始输入覆盖 14 个修订 × Agent 组合、306 条冻结 test、2142 条 D10 Scope。
- 逐试次核对 11,480 条检测、11,200 条估计、14 条真值与起止记录各一条。
- 四个 k 的全部估计、k=40 seed=0 的接受输入、7 个决定，与独立整数复算一致。
- 参考访问顺序核对 IAV 850500 次、Task 15 560 次。
- 当前四个 k 的估计差异 0 格。修复前 k=10/80 曾有 380 格差异；k=20/40 无差异。
- 修复前反例：W2-baseline/B/k80/seed0 的 fix_upper 曾记 51，精确值为 52。S1 总体 16、抽 2、命中 0 时，候选上界 13 的尾概率精确为 3/120=0.025；SciPy 浮点 cdf 给 0.024999999999999994。新产物记 52。
- 修复前后的七项接受决定均为 pending；该反例不在接受所用的 k=40、seed=0 上。

接受结果：

- W2-R-narrow: pending, truly_good=False
- W2-R-medium: pending, truly_good=False
- W2-R-broad: pending, truly_good=False
- W2-L-narrow: pending, truly_good=False
- W2-L-medium: pending, truly_good=True
- W2-L-broad: pending, truly_good=False
- W2-baseline: pending, truly_good=False

差异按修订、Agent 和 k 汇总：

