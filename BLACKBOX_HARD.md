# 第一阶段 · 只通过生成文本蒸馏

本地 Qwen3-8B NF4 模拟文本 API。固定原提示、训练池前 256 条、Qwen3-0.6B、seed 11、64 次更新、微批 2、有效批量 16。每题贪心生成一个 token，256 条均为合法大写字母，无重试。学生只读从文本解析出的类别索引，用 CE 训练。原有 runs 保持不变。仅评估 160 道开发题，未进行盲测。

| 指标 | Logits Hard | Black-box Hard |
|---|---:|---:|
| 教师标签符合金标 | 215/256 | 218/256 |
| 学生开发集正确 | 125/160 | 136/160 |
| Accuracy | 78.125% | 85.000% |
| Macro-F1 | 78.28% | 84.88% |
| 学生纯训练 | 105.6 秒 | 100.9 秒 |

学生 142 道预测不变，13 道改对，2 道改错，3 道仍错。净增 6.875 个百分点，分层配对 bootstrap 95% 区间为 +3.12 至 +10.63 个百分点。区间只描述这两个固定模型在题目抽样上的不确定性。单个训练种子无法确定提升是否稳定。

## 从三条标签追到开发集

两套教师标签一致 253/256。下表的分差仅在训练完成后从旧缓存读取，等于旧第一名减第二名。索引从 0 开始。

| 训练索引 | 旧 → 新 | 金标 | 旧分差 | 原题 |
|---|---|---|---:|---|
|55|H → G|G|0.5384|The ATM did not give me as much cash as I requested.|
|156|F → D|D|0.3237|how do i dispute a payment I didnt make|
|225|F → D|D|0.0183|My app is displaying a payment I didn't make|

| 每类答对数，满分 20 | A | B | C | D | E | F | G | H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 旧 |20|14|17|8|19|14|14|19|
| 新 |20|13|17|17|19|13|17|20|

陌生刷卡 D 多答对 9 道，吐钞金额错误 G 多答对 3 道，与训练标签变化方向一致。代价是提现手续费 B 和陌生自动扣款 F 各少答对 1 道。训练中每条样本出现 4 次，标签变化可在多次更新中改变参数轨迹。没有逐条消融，无法把具体提升归因到某一条标签。

若分数完全相同且全词表最高项属于 A–H，唯一最高项在八类中也必然第一。因而候选范围本身无法解释这三处变化。旧路径右填充并取最后有效位置，用 FP32 乘八行输出权重。新路径左填充，走模型原生生成和全词表输出。数值精度、填充与生成路径均可能影响接近的候选，具体原因未隔离。不能据此断言黑盒本身更准。

## 成本与代码阅读

本地 64 个批次、256 个逻辑查询，输入 30,402 tokens，输出 256 tokens。教师加载约 315 秒，标注 30.8 秒，峰值预留 6.23 GiB。旧路径为 1,024 条标注 118 秒，线性折算 256 条约 29.5 秒，非同规模实测。生成日志中采样选项警告来自模型默认配置，贪心生成关闭了采样。

1. [文本接口](blackbox/teacher.py) 只将新生成部分解码成字符串。对照 [旧 score](run.py#L97)，后者仍用于学生打分。
2. [采集与校验](blackbox/collect.py) 逐条记录 [原始响应](runs_blackbox/teacher/greedy.jsonl)，确认 256 条都有效后写出 answers.npy。没有教师分数文件。
3. [学生读取目标](run.py#L183) 和 [CE](run.py#L17) 完全沿用原实现。可对照 [训练日志](logs/bb_hard.log) 和 [指标](runs_blackbox/bb_hard/metrics.json)。
4. [离线分析](blackbox/analyze.py) 才读取旧标签和金标。[完整逐题差异](logs/bb_compare.log) 已保存。

## 复现

在 WSL 项目根目录使用下列命令。前两条只在新工作副本且没有 runs_blackbox 输出时执行，保留旧 runs 作对照。已有产物时只需最后一条。

```bash
source ~/.venvs/minidistilllab/bin/activate
export HF_HUB_OFFLINE=1
HF_HUB_CACHE=/mnt/d/cache/huggingface/hub python -m blackbox.collect
HF_HUB_CACHE=$HOME/.cache/mdl/hub python run.py train --teacher runs_blackbox/teacher --kind hard --n 256 --steps 64 --seed 11 --out runs_blackbox/bb_hard
python -m blackbox.analyze
```
