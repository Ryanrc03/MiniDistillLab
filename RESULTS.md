# 2026-12-17 单卡蒸馏复盘

在 BANKING77 八类开发集上，优先选 **8B 教师 → 0.6B 学生，1,024 条 hard**。139/160 与 mix 并列，Macro-F1 更高，只需保存答案。若标注预算只有 64 条且能取得八类 logits，选 soft，134/160。两者相差 5 题，配对区间为 −1.88 至 +8.12 个百分点，不能证明两者等效。

两小时预算内约 56 分钟完成。正式组墙钟约 26 分钟，纯训练 1,367 秒。0.6B 峰值预留约 1.46 GiB，1.7B 约 3.87 GiB。8B 和 4B 标注 1,024 条分别耗时 118 和 69 秒，加载另用 639 和 146 秒。机械硬盘并发读写影响加载，学生改用 WSL 本地缓存。没有改动原始训练代码。以下均为开发集，未盲测，单种子 11。

## 数据量和监督方式

| 样本数 | hard | soft | mix | soft 减 hard 的百分点及 95% 区间 |
|---:|---:|---:|---:|---|
|64|72.50%|83.75%|80.00%|+11.25 [6.25, 16.88]|
|256|78.13%|82.50%|80.63%|+4.38 [0.62, 8.12]|
|1,024|86.88%|85.63%|86.88%|−1.25 [−5.00, 3.12]|

三种方法在 64 条都超过原始学生。按各自最佳值 2 个百分点内选最小档，hard 和 mix 选 1,024，soft 选 64。按所有蒸馏组的最佳值衡量，只有 1,024 档达标。原始 0.6B 全选 H，抽查四题完整词表也首选 H，提升含纠正答案偏好的收益。

## 256 条 hard 的师生矩阵

| 教师 | 0.6B | 1.7B | 升级学生 |
|---|---:|---:|---:|
|4B|69.38%|71.25%|+1.88 pp|
|8B|78.13%|75.63%|−2.50 pp|

换成 8B 教师后，小学生多答对 14 题，大学生多答对 7 题。前者区间为 +3.12 至 +14.37 pp，后者跨零。升级学生的两组区间均跨零。相比之下，更值得先改进标签。4B、8B 在这批训练题上分别有 83、41 条与金标不符。金标组答对 141 题，比 256 hard 多 16 题。8B 的 41 条分歧里有 16 条来自 D 和 F 互相混淆。建议优先复核银行卡消费与直接扣款，以及部分吐钞与完全失败。

## 代码导读

1. [task.py](task.py#L44) 用固定种子构造嵌套前缀。每类开发集 20 道，一道题占 0.625 个百分点。只排除规范化后重复的文字，语义近似仍可能存在。
2. [score](run.py#L97) 将两个不同长度的问题右填充，在每行 lengths − 1 取最后一个有效向量。用八个字母对应的输出权重计算两个样本各八个分数。取最后一列可能读到填充位置。八个字母的 token ID 已核对为 32–39。
3. [loss_fn](run.py#L17) 中 hard 读答案索引，soft 先把师生分数都除以 2，再对学生取 log_softmax、教师取 softmax，计算 KL(教师‖学生) 后乘 4。mix 平均两种损失。保留候选类别有助于少样本学习的假设符合这次观察，不能据此确认因果机制。不同损失的绝对大小不可横比。
4. [训练循环](run.py#L219) 每个微批的平均损失乘 2/16，累计 8 次反传，再裁剪、更新 LoRA。0.6B 只训练约 115 万个参数。64 条重复 16 遍，1,024 条只过一遍，所以三档耗时相近。比较的是固定更新预算。
5. [compare.py](compare.py#L12) 对同题正误差按类别重采样 5,000 次。区间只描述题目抽样的不确定性，未覆盖训练种子、样本池或多重比较。下文改对、改错均相对所列对照。A/B/C 为刷卡、提现、转账手续费，D/E/F 为陌生刷卡、提现、自动扣款，G/H 为吐钞金额错误、取款失败。

## 逐组实测

|实验|答对|准确率|宏 F1|加载秒|训练秒|总秒|峰值 GiB|首末记录 loss|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|[s06](logs/s06.log)|20|12.500%|0.0278|0.7|0.0|3.5|1.41|—|
|[s17](logs/s17.log)|60|37.500%|0.3409|229.2|0.0|248.4|3.79|—|
|[t8](logs/t8.log)|137|85.625%|0.8561|638.9|0.0|777.8|6.16|—|
|[t4](logs/t4.log)|110|68.750%|0.6708|146.3|0.0|226.8|3.81|—|
|[pilot_t8_s06_256_hard_11](logs/pilot_t8_s06_256_hard_11.log)|22|13.750%|0.0508|1.2|14.3|19.0|1.46|3.5311 → 1.8214|
|[pilot_t8_s17_256_hard_11](logs/pilot_t8_s17_256_hard_11.log)|79|49.375%|0.4644|4.2|14.9|24.4|3.86|9.7332 → 2.0505|
|[t8_s06_256_hard_11](logs/t8_s06_256_hard_11.log)|125|78.125%|0.7828|1.4|105.6|110.5|1.46|3.5311 → 0.5999|
|[t8_s06_256_soft_11](logs/t8_s06_256_soft_11.log)|132|82.500%|0.8254|0.7|100.8|105.0|1.46|8.9694 → 1.1029|
|[t8_s06_256_mix_11](logs/t8_s06_256_mix_11.log)|129|80.625%|0.8056|0.8|101.7|105.8|1.46|6.2503 → 1.0271|
|[ref_s06_256_gold_11](logs/ref_s06_256_gold_11.log)|141|88.125%|0.8835|0.6|107.9|111.9|1.46|3.5311 → 0.7049|
|[t8_s06_64_hard_11](logs/t8_s06_64_hard_11.log)|116|72.500%|0.7178|0.7|101.2|105.3|1.46|4.4819 → 0.0|
|[t8_s06_64_soft_11](logs/t8_s06_64_soft_11.log)|134|83.750%|0.8370|0.7|101.6|105.5|1.46|9.9653 → 0.1499|
|[t8_s06_64_mix_11](logs/t8_s06_64_mix_11.log)|128|80.000%|0.7953|0.6|106.8|110.7|1.46|7.2236 → 0.2442|
|[t8_s06_1024_hard_11](logs/t8_s06_1024_hard_11.log)|139|86.875%|0.8643|0.7|99.6|103.8|1.46|4.1744 → 0.6383|
|[t8_s06_1024_soft_11](logs/t8_s06_1024_soft_11.log)|137|85.625%|0.8495|0.7|100.8|104.9|1.46|8.5786 → 1.059|
|[t8_s06_1024_mix_11](logs/t8_s06_1024_mix_11.log)|139|86.875%|0.8573|0.7|108.2|112.4|1.46|6.3765 → 1.0564|
|[t4_s06_256_hard_11](logs/t4_s06_256_hard_11.log)|111|69.375%|0.6743|0.7|101.0|105.2|1.46|3.248 → 0.3365|
|[t4_s17_256_hard_11](logs/t4_s17_256_hard_11.log)|114|71.250%|0.6974|10.3|117.3|133.3|3.87|8.9976 → 0.2929|
|[t8_s17_256_hard_11](logs/t8_s17_256_hard_11.log)|121|75.625%|0.7532|1.7|115.0|122.5|3.87|9.7332 → 0.3549|

## 逐组对照与错例

### t8_s06_256_hard_11 对照 s06 

D → E 为最常见混淆， 9 题。

- dev B-A 65.62 pp, paired bootstrap 95% [59.38, 71.25] pp
- B wins 106 A wins 1 same prediction 26
- 改对 Why was I charged for getting cash? H → B 真值 B
- 改错 I wasn't able to withdraw money at an ATM H → E 真值 H

### t8_s06_256_soft_11 对照 256 hard 

D → F 为最常见混淆， 7 题。

- dev B-A 4.38 pp, paired bootstrap 95% [0.62, 8.12] pp
- B wins 9 A wins 2 same prediction 140
- 改对 There are a couple payments with my card shown that I'm not responsible for. What is going on? Maybe someone has access to my account. E → D 真值 D
- 改错 There are funds showing in my app that I did not receive. E → F 真值 E

### t8_s06_256_mix_11 对照 256 hard 

D → F 为最常见混淆， 8 题。

- dev B-A 2.50 pp, paired bootstrap 95% [-1.25, 6.25] pp
- B wins 7 A wins 3 same prediction 144
- 改对 There are a couple payments with my card shown that I'm not responsible for. What is going on? Maybe someone has access to my account. E → D 真值 D
- 改错 There are funds showing in my app that I did not receive. E → F 真值 E

### ref_s06_256_gold_11 对照 256 hard 

F → D 为最常见混淆， 4 题。

- dev B-A 10.00 pp, paired bootstrap 95% [5.00, 15.00] pp
- B wins 21 A wins 5 same prediction 129
- 改对 I did not charge my account for that transaction.  That's an error. E → D 真值 D
- 改错 I just saw some charges on my card from the past days that I dont recognize, I need to freeze the card asap! Will I be able to get my money back? D → F 真值 D

### t8_s06_64_hard_11 对照 s06 

B → H 为最常见混淆， 9 题。

- dev B-A 60.00 pp, paired bootstrap 95% [53.75, 65.63] pp
- B wins 96 A wins 0 same prediction 38
- 改对 Weird Direct Debit payment H → F 真值 F

### t8_s06_64_soft_11 对照 64 hard 

F → D 为最常见混淆， 7 题。

- dev B-A 11.25 pp, paired bootstrap 95% [6.25, 16.88] pp
- B wins 21 A wins 3 same prediction 134
- 改对 Why was I charged for getting cash? H → B 真值 B
- 改错 There is a debit paymet that I don't recognize. F → D 真值 F

### t8_s06_64_mix_11 对照 64 hard 

B → H 为最常见混淆， 8 题。

- dev B-A 7.50 pp, paired bootstrap 95% [3.12, 11.88] pp
- B wins 15 A wins 3 same prediction 137
- 改对 There seems to be a couple of payments listed in the app I know weren't made by me. Is there a possibility someone has access to my card? Can you find out what's going on? E → D 真值 D
- 改错 Money was taken out without my consent, E → H 真值 E

### t8_s06_1024_hard_11 对照 s06 

G → H 为最常见混淆， 9 题。

- dev B-A 74.38 pp, paired bootstrap 95% [69.38, 78.75] pp
- B wins 121 A wins 2 same prediction 27
- 改对 Why was I charged for getting cash? H → B 真值 B
- 改错 Why am I having trouble withdrawing cash? H → B 真值 H

### t8_s06_1024_soft_11 对照 1024 hard 

G → H 为最常见混淆， 9 题。

- dev B-A -1.25 pp, paired bootstrap 95% [-5.00, 3.12] pp
- B wins 5 A wins 7 same prediction 147
- 改对 The ATM didn't give me the full requested amount H → G 真值 G
- 改错 I did not charge my account for that transaction.  That's an error. D → F 真值 D

### t8_s06_1024_mix_11 对照 1024 hard 

G → H 为最常见混淆， 11 题。

- dev B-A 0.00 pp, paired bootstrap 95% [-3.12, 3.12] pp
- B wins 4 A wins 4 same prediction 152
- 改对 Why am I having trouble withdrawing cash? B → H 真值 H
- 改错 Help, your app is showing a larger WD than I actually did earlier at an ATM. G → H 真值 G

### t4_s06_256_hard_11 对照 8B → 0.6B hard 

G → H 为最常见混淆， 19 题。

- dev B-A -8.75 pp, paired bootstrap 95% [-14.37, -3.12] pp
- B wins 11 A wins 25 same prediction 112
- 改对 I did not charge my account for that transaction.  That's an error. E → D 真值 D
- 改错 There is a debit paymet that I don't recognize. F → D 真值 F

### t4_s17_256_hard_11 对照 4B → 0.6B hard 

G → H 为最常见混淆， 18 题。

- dev B-A 1.88 pp, paired bootstrap 95% [-3.12, 6.88] pp
- B wins 10 A wins 7 same prediction 142
- 改对 I tried to transfer money to a receiver and they didn't get the right amount. What is going on and who do I contact to help me? G → C 真值 C
- 改错 There are automatic debits on my account that I did not make. F → D 真值 F

### t8_s17_256_hard_11 对照 4B → 1.7B hard 

B → E 为最常见混淆， 7 题。

- dev B-A 4.38 pp, paired bootstrap 95% [-1.88, 10.63] pp
- B wins 23 A wins 16 same prediction 113
- 改对 There is a debit paymet that I don't recognize. D → F 真值 F
- 改错 I made a transfer and the person I transferred the money to didn't receive the right amount? Why did this happen and how do I get the rest of the money to them? C → F 真值 C
