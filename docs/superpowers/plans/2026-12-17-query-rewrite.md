# MiniDistillLab · Query Rewrite 联合蒸馏 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在同一批 BANKING77 问题上，测清联合生成对意图分类、改写质量和单卡推理成本的影响。

**Architecture:** 增量扩展 `rewrite/`，复用原有划分、模型加载、批次顺序、教师意图缓存和 E1 适配器。所有学生共用一份冻结的改写数据，从同一基座分别训练，各组共享逐题评估。新产物放在 `runs_rewrite/`。

**Tech Stack:** 沿用 WSL、PyTorch、Transformers、PEFT、bitsandbytes、NumPy 和标准库 unittest，版本见 [requirements.txt](../../../requirements.txt) 及 E1 运行记录。

**Spec:** [本轮需求与实验矩阵](#本轮需求与实验矩阵) · [E1 说明](../../../BLACKBOX_HARD.md) · [实际配置](../../../runs_blackbox/bb_hard/metrics.json) · [原实验计划](../../../EXPERIMENT_PLAN.md)

## 12 小时执行安排

**当前只做规划。** 0A 已完成，[16 条预览](../../../runs_rewrite/teacher/review.html) 保持只读。收到执行指令时才开始计时。12 小时是连续墙钟上限，包含开发、测试、模型加载、等待、失败恢复和报告。提前完成即可交付。全程使用本机离线缓存，单卡串行，不调外部 API。

| 累计时间 | 分钟 | 工作 | 本段结束前保存的证据 |
|---|---:|---|---|
| 00:00–00:30 | 30 | 核验环境与 E1，补跨批次对齐测试，准备新版改写提示 | 复算 136/160，核对模型版本、显存和缓存，保存运行配置 |
| 00:30–01:30 | 60 | 同题比较两版提示，选定一版，生成其余训练数据并质检 | 16 对比较、256 条训练记录、质检清单和哈希 |
| 01:30–03:30 | 120 | 实现生成式 SFT 与解析，试跑后训练 E2、E3 | 掩码和梯度测试、步速、峰值显存、两份正式 LoRA |
| 03:30–04:30 | 60 | 逐题生成 dev，检查 JSON 和意图，校准推理与裁判速度 | 每组 160 条预测、分类差异、预计剩余时间 |
| 04:30–06:00 | 90 | 8B 匿名双向评改写，检查实体与语义 | E3 对 E2、E2 对原文的判词、分歧和抽查记录 |
| 06:00–07:30 | 90 | 同机推理基准与开发集汇总 | E1、E2、E3、E1+E2 的 p50/p95、显存及联合成功率 |
| 07:30–08:30 | 60 | 预算允许时依次补 E1-gen、E4 | 同格式分类对照、字段顺序对照，记录未跑项及原因 |
| 08:30–10:30 | 120 | 达到下述条件后，冻结 E1、E2、E3，一次性盲测 | 独立的 test 预测、评判、置信区间，或保持封存的原因 |
| 10:30–11:15 | 45 | 异常恢复、核查分歧、复核错例 | 运行完整性检查、错误分类、可复现命令 |
| 11:15–12:00 | 45 | 停止新增实验，复算、写报告并验收 | 结果表、逐题对照页、结论和局限 |

### 预算依据与取舍

- [0A 实测](../../../runs_rewrite/teacher/pilot_metrics.json) 加载 407.8 秒，16 条生成 18.16 秒，预留峰值 6.16 GiB。相同吞吐下，新增 16 条对照加 240 条约需 4.8 分钟纯生成。一次冷启动约合 11.6 分钟，不含复核、重采和磁盘波动。[E1 实测](../../../runs_blackbox/bb_hard/metrics.json) 64 步约 101 秒，只能作分类参照。表中各段均为预算，尚无本机生成式 SFT、裁判和端到端延迟实测。
- 前 8 个试训更新用来估算正式训练时长，最长样本另测峰值。用 16 道 dev 题测每组生成、单请求延迟及裁判速度，记录预热与稳定吞吐。双向裁判每个对照最多 320 次调用，两组共 640 次。盲测只做 E3 对 E2，最多再 640 次。按实测批耗时 × 剩余批数，另加冷启动和 30% 余量。相同模型的裁判任务尽量在一次加载中完成。
- **优先级**为 E1/E2/E3 全量 dev 质量与成本、冻结后盲测、E1-gen、E4。先预留盲测及最后 90 分钟，再决定是否启动诊断组。超时时先取消 E4，再取消 E1-gen。仍不足时保留完整 dev 和报告，盲测整批留待后续。禁止抽掉难题、缩减训练规模、用部分盲测结果充作全量。若主线仍受阻，按完成量和实际分母报告缺口。首轮不扩到 1,024 条，不做多种子或超参搜索。
- 每阶段记录开始时间、耗时、样本数、命令、哈希和异常。按 ID 恢复已验证的采集与评判，训练失败从相同基座重启，失败记录另存。显存不足先释放其他实验进程占用的模型，再查长度和填充。评估可降低批量并记录，正式训练不暗改微批和梯度累积。任何外部进程都不由实验脚本终止。

### 0A 到 0B 的选择规则

原版 16 条有 3 条原样返回、6 条建议复核。新版明确保留求助、否定、不确定性、时间与金额角色，修正疑问句标点和不自然搭配，避免无益的英美拼写替换。只在同一批训练题上选提示。先比新增事实、金额角色颠倒、遗漏请求等严重错误数，较少者优先。持平再比语法、标点和冗余得到改善且未损害原意的题数，仍平则沿用原版。记录逐题理由，不拼接两版的最佳答案。

原缓存只读。将胜出版本的 16 条连同来源和提示哈希写入新目录 `runs_rewrite/teacher_final/`，只补余下 240 个 ID。复核异常行并保留原始响应。必要时用同一教师按明确的错误类型重采，记录修订指令，单列修订数。E1 意图标签全程不改。尤其保留 #05 的费用问题与缓存标签冲突，单列为训练数据风险，不用这条训练样本证明泛化。

### 盲测与交付条件

1. dev 每组 ID 完整，复算 E1、解析、损失、配对和裁判测试通过，确认没有采集错位或泄漏。冻结适配器、提示、解析、解码、评分及分析规则，写入 `runs_rewrite/frozen.json`。**不以 dev 分数高低决定是否盲测**。时间不足或流程未通过时保持封存。
2. 冻结后按既定名单 E1、E2、E3 在 320 条 test 上各推理一次。只输入原文。E1+E2 用同题两份独立结果合成。按原标准对 E3 与 E2 交换顺序盲评，记录无效、分歧、金额角色及新增事实。开发集与测试集分表，禁止根据 test 结果改提示、选模型或再次调参。计时基准固定用 dev。
3. 报告分开回答分类变化、改写收益、单模型替代成本。各列出绝对值、配对差值、区间及一正一反的例子（如有）。联合成功率按同题取交集，不能用两个平均分相乘。缺少业务可接受的退化阈值时，给出观测到的得失，不宣称等效。单种子、同一教师兼任裁判和实体样本稀少均写入局限。

## 本轮需求与实验矩阵

单轮英文银行客服短文本，不提供历史。规范口语、修正语法、删除冗余，保留语义、否定、疑问、不确定性和原文未明确的细节。允许原句已经合格时原样返回。不得回答问题、给建议或补充事实。

| 组别 | 学生目标示例 | 用途 |
|---|---|---|
| E1 已完成 | 对 A–H 八个候选打分 | 复用 `runs_blackbox/bb_hard`，136/160，Accuracy 85.00%，Macro-F1 84.88% |
| E2 必做 | `{"rewrite":"Why was I charged?"}` | 独立改写。建议同用 JSON，控制格式差异 |
| E3 必做 | `{"intent":"transfer_fee_charged","rewrite":"Why was I charged?"}` | 一次生成两项，意图在前 |
| E4 可选 | `{"rewrite":"Why was I charged?","intent":"transfer_fee_charged"}` | 仅对调目标与提示中的字段顺序，检验先生成意图的影响 |
| E1-gen 可选诊断 | `{"intent":"transfer_fee_charged"}` | 与 E3 同用全词表生成，拆分分类接口变化和加入改写监督的影响 |

示例输入为 `why was i chargged`。其中 `transfer_fee_charged` 仅演示缓存标签，单凭原句不能确定是转账。若输出 “Why was I charged a transfer fee?”，即使预测类别正确，改写也应判为新增事实。

**主线新增 E2、E3 两次正式训练。** E3 对 E1 衡量换用联合模型的实际效果。原 [score](../../../run.py#L97) 只比较八个候选，E3 还要学完整标签、JSON 和停止位置。E1-gen 帮助区分分类接口变化与联合监督的影响。E3 对 E2 衡量联合方案的改写收益。E4 用于检查先生成意图的影响，同时改变了意图的预测位置，解读时保留这一限制。

## Global Constraints

- [task.py](../../../task.py) 中现有八类、`pool[:256]`、dev 160（每类 20）、划分种子 20261217。沿用原去重和签名流程。盲测 320 条封存至满足上面的冻结条件。原 [1,024 条实验](../../../RESULTS.md) 使用另一套教师缓存，单独保留。
- Qwen3-8B NF4 → Qwen3-0.6B BF16，关闭思考。校验 [教师版本](../../../runs_blackbox/teacher/metrics.json) 和 E1 学生 revision。训练意图只取同索引 `runs_blackbox/teacher/answers.npy`，按 `list(task.LABELS)` 映射。金标仅用于划分和评估。
- 独立初始化 LoRA，q_proj/v_proj，r=8，alpha=16，dropout=0.05，梯度检查点开启。seed 11，64 次更新，微批 2，累积 8 次，有效批量 16，每题 4 遍。AdamW，lr=2e-4，weight_decay=0.01，梯度裁剪 1.0。固定样本与步数，另报有效监督 token 数、耗时和显存，不承诺等算力。
- 单张 RTX 3060 12 GiB，教师、学生、裁判分进程依次运行。保留 `run.py`、`task.py`、`blackbox/`、`runs/` 和 `runs_blackbox/`。新实验拒绝覆盖已有结果，试跑与正式产物分开。当前目录没有 Git 元数据，每项以独立测试和产物验收收尾。

## Review Focus

1. 模糊手续费问题不能因意图标签被改成转账手续费。任务 1 和 4。
2. 断点续采错行、漏行或替换难题会破坏同题对照。任务 1。
3. 长短答案混合时，提示和填充不能贡献损失，短微批不能被额外加权。任务 2。
4. JSON 截断、重复键、未知类别和字段逆序需分别统计，禁止只评有效行。任务 3。
5. “要求 40，实收 20”被对调时数值仍齐全。任务 4 要检查金额角色。

---

## 实施顺序和验收

### 任务 1 · 先验收 16 条，再补齐 256 条

0A 已新增 `rewrite/__init__.py`、`rewrite/data.py`、`rewrite/collect.py`、`tests/test_rewrite_data.py`。0B 在这些文件内增量开发。

- [x] 写测试后运行 `python -m unittest discover -s tests -p test_rewrite_data.py -v`，先确认新模块缺失导致失败。

```python
self.assertNotIn("transfer_fee_charged", teacher_prompt("why was i chargged"))
self.assertEqual(make_row(0, "q", 4, "Q?")["intent"], "cash_withdrawal_not_recognised")
self.assertRaises(ValueError, validate_rows, [row0, row0], ["q", "r"])
self.assertRaises(ValueError, validate_rows, [row1, row0], ["q", "r"])
self.assertRaises(ValueError, validate_rows, [row0], ["q", "r"])
```

- [x] 在 data.py 实现 `teacher_prompt(query: str) -> str`、`make_row(i: int, query: str, label: int, rewrite: str) -> dict` 和 `validate_rows(rows: list[dict], queries: list[str]) -> None`。行字段为 `sample_id, query, intent, rewrite`。核对签名、教师来源、256 个合法索引和 greedy.jsonl 原始响应，按序校验原文。
- [x] 在 collect.py 复用 [TextTeacher](../../../blackbox/teacher.py) 的初始化及分词器、模型。新建多 token 贪心生成入口，旧 `query()` 限制为一个 token。只传原句和改写规则，仅解码新增文本。初始上限 128 个新 token，记录停止原因。逐条保存 `runs_rewrite/teacher/attempts.jsonl`、提示哈希、版本、耗时和 token 数。
- [x] 0A 原版生成 16 条，已核对逐题原始响应与缓存，5 项单元测试和 `check.py` 通过。保留原始预览。
- [ ] 0B 在 `tests/test_rewrite_data.py` 新增跨批次、断点续采和提示不匹配测试。覆盖第 3、4 号跨批边界、错配标签、遗漏或重复 ID、重复启动拒绝覆盖、提示哈希变化拒绝续采。先运行本节 unittest 命令确认新增测试失败。
- [ ] 扩展 `rewrite.collect` 支持版本、指定输出、256 条和断点续采。依上文规则同题比较两版。重跑测试通过后续采。空响应、截断、答题、金额变化或疑似补事实进入复核，保留原响应与重采原因，不用金标修正或删题。未解决的严重错误阻止封版。
- [ ] 将 256 条验收结果写入 `runs_rewrite/teacher_final/train.jsonl` 和同目录 `manifest.json`，记录文件哈希。核对 256 个 ID 与 E1 一一对应，所有学生共用一个版本。另报复制率和按固定种子抽查的 32 条质检记录。

### 任务 2 · 新增生成式训练入口

新增 `rewrite/sft.py`、`rewrite/train.py`、`tests/test_rewrite_sft.py`。

- [ ] 先运行 `python -m unittest discover -s tests -p test_rewrite_sft.py -v` 确认以下测试失败。用含引号的输入和不等长答案构造两组微批。

```python
self.assertEqual(list(json.loads(target(row, "e2"))), ["rewrite"])
self.assertEqual(list(json.loads(target(row, "e3"))), ["intent", "rewrite"])
self.assertEqual(list(json.loads(target(row, "e4"))), ["rewrite", "intent"])
self.assertTrue((labels[~answer_mask] == -100).all())
self.assertEqual(labels[0, last_answer_pos].item(), eos_id)
torch.testing.assert_close(accumulated_grad, full_batch_grad)
```

- [ ] 在 sft.py 实现 `prompt(query: str, mode: str) -> str`、`target(row: dict, mode: str) -> str`、`encode_pair(tok, row: dict, mode: str) -> tuple[list[int], list[int]]`。提示共享英文改写规则，联合组列出固定八类及描述，绝不传本题标签。紧凑 JSON 按插入顺序序列化。用 chat template 定位助手答案，监督到结束符，提示和右填充置 -100。检查长度，禁止静默截断。
- [ ] 在 train.py 复用 `run.load_model`、`run.batches`、`run.sync` 与 E1 超参。全词表因果 CE 只移位一次。每次更新先统计 16 条移位后非 -100 的总 token 数，各微批 CE 求和除以该总数后反传，最后裁剪和更新。禁用 KL、额外任务权重及 E1 适配器热启动。
- [ ] 重跑测试应全通过。E2/E3 各做一次最长样本试跑，检查非零有限梯度、生成停止、显存和步时。正式训练重新初始化。可选 e1_gen 只输出 intent，e4 按反序输出两字段。每组保存适配器、配置、缓存哈希、实际步数、监督 token 总数和耗时。先验收 E2，再训练 E3。

### 任务 3 · 逐题生成和分类评估

新增 `rewrite/predict.py`、`rewrite/metrics.py`、`tests/test_rewrite_metrics.py`。

- [ ] 用 `python -m unittest discover -s tests -p test_rewrite_metrics.py -v` 验证失败。另测缺键、空串、额外键、非字符串及围栏文本。

```python
self.assertFalse(parse('{"rewrite":"x"', "e2")["valid"])
self.assertFalse(parse('{"rewrite":"x","rewrite":"y"}', "e2")["valid"])
self.assertFalse(parse('{"intent":"other","rewrite":"x"}', "e3")["valid"])
self.assertFalse(parse(target(row, "e4"), "e3")["order_ok"])
self.assertEqual(intent_metrics([0, 1], [0, None])["acc"], 0.5)
```

- [ ] 在 predict.py 用训练时同一 `prompt` 做无约束贪心生成，左填充，截去输入，统一 128 新 token 上限。只输入 dev 原句。写 `runs_rewrite/<mode>/dev.jsonl`，保留 ID、原始输出、停止原因、输出长度及解析结果。
- [ ] 在 metrics.py 实现 `parse(text: str, mode: str) -> dict` 和 `intent_metrics(gold: list[int], pred: list[int | None]) -> dict`。严格校验 JSON、键和类型。字段逆序仍可评分，单列顺序符合率。无效响应整题失败，不重试。用八行九列混淆矩阵保留无效列，宏 F1 只平均八个真类，漏答计 FN。
- [ ] 重跑测试应全通过。只读 E1 的 `dev.npy` 取 argmax，复算到 136/160 和 Macro-F1 0.848824739。校验所有组的签名、顺序、160 个唯一 ID。列出 E3 对 E1 改对、改错及无效题，分开看格式和分类错误。

### 任务 4 · 改写是否忠实且更清楚

新增 `rewrite/judge.py`、`tests/test_rewrite_quality.py`，扩展 `rewrite/metrics.py`。

- [ ] 先运行 `python -m unittest discover -s tests -p test_rewrite_quality.py -v` 验证失败。固定一组裁判模拟响应，验证换位后的胜负还原和缺失处理。

```python
self.assertFalse(entity_check("Asked for $40, got $20", "Asked for $20, got $40")["roles_ok"])
self.assertIsNone(entity_check("Why was I charged?", "Why was I charged?")["recall"])
self.assertTrue(entity_check("I got $20", "I got $30")["added"])
self.assertTrue(entity_check("why was i chargged", "Why was I charged a transfer fee?")["channel_added"])
self.assertEqual(resolve_votes("A", "A"), "inconsistent")  # 第二轮已交换候选
self.assertEqual(resolve_votes("A", "B"), "first")
```

- [ ] 实现 `entity_check(query: str, rewrite: str) -> dict`。匹配金额、币种、日期、数字和标识符，规范等值写法，按出现次数计算保留数 / 原实体数。无实体不进该分母。单列新增实体、覆盖题数和全部受影响原句。对 requested / received / recorded 角色做规则检查，歧义手审。dev 仅 9/160 命中数字或常见货币标记，全部逐条复核。对原句未提及、改写新出现的 transfer / ATM / card / direct debit 标记 `channel_added`，交由语义评审复核。否定与授权关系另作语义检查。
- [ ] 实现 `judge_prompt(query: str, a: str, b: str) -> str`、`resolve_votes(ab: str, ba: str) -> str`。本地 8B NF4 分两轮交换匿名候选，隐藏组别、标签和教师答案。每个候选分别判等义、有无增删事实、语法、清晰与简洁，再给出 A/B/平手和理由。忠实优先，原句已清楚可平手。保存原始判词，等义判定也要求两轮一致。裁判解析失败和换位矛盾进入复核，不默算平局。
- [ ] 重跑测试应全通过。比较 E3 与 E2，另比 E2 与原文直出，报告各组原文等义通过数 / 160、照抄率、实体保留率、胜平负和未决数。无效学生输出等义计失败、实体计零保留；双无效单列。裁判未决项同时给出通过率上下界。按每类 4 条盲审 32 题及所有严重分歧，记录教师兼任裁判的偏差。另看 E3 意图正确和错误两组各有多少改写引入了推断。

### 任务 5 · 同机比较一次调用和两次调用

新增 `rewrite/bench.py`、`rewrite/report.py`、`tests/test_rewrite_report.py`，交付 `runs_rewrite/report.md`。

- [ ] 运行 `python -m unittest discover -s tests -p test_rewrite_report.py -v` 确认失败。用乱序 ID、缺记录和错峰耗时检查配对。

```python
self.assertRaises(ValueError, pair_by_id, [{"sample_id": 1}], [{"sample_id": 2}])
self.assertEqual(pair_by_id([{"sample_id": 1}], [{"sample_id": 1}])[0][1]["sample_id"], 1)
self.assertEqual(latency_summary([11, 11, 11])["p95_ms"], 11)
```

- [ ] 在 bench.py 实现 `latency_summary(ms: list[float]) -> dict`。单独进程测 E1、E2、E3 和 E1+E2 双模型常驻串行。后者两份基座各加载自己的 LoRA，同一请求分别输入原文，直接对整条链计时。E1 保留八类打分，生成组开启 KV cache。若双模型无法常驻，记录 OOM，另测共享基座切换 LoRA 并单列。
- [ ] 相同设备和精度，batch=1，每组预热 10 次，按相同顺序跑 160 题共 3 轮。CUDA 同步，计入模板、分词、模型、解码和解析。报告端到端 p50/p95、平均输出 token、预热后重置峰值统计所得 allocated/reserved GiB，加载时间单列。禁止相加各组 p95 或用旧训练峰值代替推理峰值。
- [ ] 在 report.py 实现 `pair_by_id(a: list[dict], b: list[dict]) -> list[tuple[dict, dict]]`，统一按 sample_id 对齐。拒绝重复或缺失。按 [compare.py](../../../compare.py) 的类别分层配对重采样 5,000 次，seed 11，每次重算准确率、宏 F1、等义率的组间差，以及 E3 对 E2 的净胜率（胜数减负数后除以 160，另列未决范围），报告 95% 区间。单种子区间只反映题目抽样波动。
- [ ] 运行 `python -m unittest discover -s tests -v` 全部通过后产出下表，并附原句、E2/E3、分类正误和裁判理由的典型改进与退化案例。附诊断组的执行状态、实际墙钟与后续建议。

| 研究问题 | 首要比较 | 结论边界 |
|---|---|---|
| 分类有无退化 | E3 − E1 的 Accuracy、Macro-F1、无效率与逐题得失 | 区间跨零时保留不确定性，不能宣称等效 |
| 意图是否帮助改写 | E3 对 E2 的等义率、实体保留、盲评净胜率及新增事实 | 只复制原句可能等义满分，必须同时看语言质量和改写需求 |
| 一个学生能否替代两个 | E3 对 E1+E2 的双任务同时成功率、p50/p95 和峰值显存 | 同时成功要求格式有效、意图正确、等义且无关键实体错误。未给业务容忍度，首轮只报告质量与成本的取舍 |

## 最后验收

以下是执行时要完成的检查。当前 `rewrite.collect` 只支持 16 条，后续模块仍需实现。沿用 WSL 虚拟环境 `~/.venvs/minidistilllab`，教师与裁判使用 `/mnt/d/cache/huggingface/hub`，学生使用 `$HOME/.cache/mdl/hub`，设置 `HF_HUB_OFFLINE=1`。

- [ ] 在 `tests/test_rewrite_report.py` 验证无冻结记录拒绝盲测、适配器或提示哈希变化拒绝运行、已有完整预测拒绝覆盖。使用合成样本验证 dev 与 test 不会混入同一张表。先验证新增测试失败，再在 `rewrite/predict.py`、`rewrite/judge.py` 和 `rewrite/report.py` 加入相应检查。
- [ ] 运行 `python check.py` 与 `python -m unittest discover -s tests -v`，验证旧逻辑和新测试全部通过。先完成此项，再允许一次性盲测。
- [ ] 按每组、每个划分核对唯一 ID、分母、评分输入和原始输出。推理耗时、训练耗时与教师成本分表。将实际版本、运行命令、验收状态和失败原因写入 `runs_rewrite/run_log.md`。
- [ ] 由 `rewrite/report.py` 导出 `runs_rewrite/report.md`、`runs_rewrite/summary.csv` 和 `runs_rewrite/review.html`。逐题页可按改对、改错、语义变化、实体异常、无效 JSON 和裁判分歧筛选。保留数据清单、模型适配器、预测和判词供复核。
