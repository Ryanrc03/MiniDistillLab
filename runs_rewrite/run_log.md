# Query Rewrite 运行记录

本机 WSL，RTX 3060，PyTorch 2.8.0+cu128。2026-12-18 00:39（芝加哥时间）开始。所有原实验目录只读。0A 结果原样保留。实际训练、各轮评测与冻结版本分别见 [训练](main.log)、[诊断](extra.log)、[测速](bench.log)、[裁判校准](calibration.log)、[冻结清单](frozen.json)、[盲测](test.log)。

## 数据选择

原始版本见 [0A](teacher/review.html)，[第二版](teacher_final/v2.jsonl) 使用同 16 条训练题。逐题取舍如下，最终统一使用第二版。标准优先保留求助和原意，再看语言质量。两版都存在润色不足。未用训练金标替换 E1 教师意图。

|ID|第二版与第一版相比|
|---|---|
|0|两版都补了冠词，第二版保留 now|
|1|恢复 Help! 和原时态，保留不确定性|
|2|补句号|
|3|拆句，但时态搭配仍不够自然|
|4|两者均忠实，第二版保留 as|
|5|原句保留，费用和失败的缓存冲突未强制修正|
|6|两版相同，保留 may|
|7|均未修正重复表达|
|8|保留已通顺的原文|
|9|拆分疑问句，第一版对 make payments 的搭配更好|
|10|保留英式拼写|
|11|未作无必要的缩写|
|12|保留数字顺序和金额角色，两版都未添加币种|
|13|修正问号|
|14|误加问号，回到同一教师修订|
|15|两版均修正 make a payment|

[原始输出](teacher_final/attempts.jsonl) → [定向重采规则](teacher_final/fix.json) → [复核记录](teacher_final/reviewed.jsonl) → [256 条数据](teacher_final/train.jsonl)。逐行核对缓存和原文，另外以 random.Random(11).sample(range(256),32) 抽查，重点核对句型、金额、否定和新增渠道。7 条重采中 #137 仍有冗余，未手工修改。最终 106/256 原样返回。0A 和当前采集均保持单轮，提示不含意图。

## 可复现步骤

从项目根目录使用 WSL。已存在的训练及盲测目录拒绝覆盖。以下复现实验须在独立副本中保存产物，保留原 E1 和 0A 缓存。只读复算可在当前目录直接运行最后一条。

```bash
source ~/.venvs/minidistilllab/bin/activate
export HF_HUB_OFFLINE=1
export HF_HUB_CACHE=/mnt/d/cache/huggingface/hub
# 复现采集前将 teacher_final/choice.txt 和 fix.json 放在副本同路径
python -m rewrite.prepare
bash rewrite/stages.sh main
bash rewrite/stages.sh extra
bash rewrite/stages.sh bench
bash rewrite/stages.sh judge dev
# 仅在新实验且冻结条件满足时进行
bash rewrite/stages.sh test
python -m rewrite.report dev test
```

本轮先加载 TextTeacher 再调用 prepare。原定主线外的两组在开发集评审前训练，避免额外加载。启动阶段脚本的 Windows 行尾已修正，实际运行用 LF。PEFT 保存时提示未找到远端配置，词表未改变，所有适配器均成功从本地加载。训练批量和超参没有调整。训练只对答案位置计算全词表投影，按每次更新中的有效答案 token 数归一化。

## 裁判与质检

首轮判词大量重复提示示例。去示例版本在 12 个合成有序对上通过 4 个；第三版无法可靠解析，已提前停止。旧判词和部分第三版记录留存，不参与正式结果。最终先给简短理由再输出 JSON，校准通过 11/12，唯一错误是对调候选后漏判删除求助。六个合成样本各交换一次，并非 12 个独立验证题。正式结果只读 *_json.jsonl。教师同时担任评审，有偏好风险。交换后不一致的结论保留为未决，不重采学生回答。

开发集分层抽查每类 4 题，隐藏候选顺序。ID 为 1、4、7、19、22、25、27、29、35、36、46、52、58、67、83、86、88、93、108、122、124、126、130、131、133、135、141、142、146、148、150、151。由执行助手复核，部分题此前已看过，不构成独立人工标注。#25 保留要求与实际金额，#142 两版都残留不完整句子，#122 原样复制仍显生硬。9 条带数字 dev 题的金额角色逐条核对通过。#42、#72 和 #84 的语义评分不稳定，含语法错误与近义改写，未据此手工覆盖裁判。

