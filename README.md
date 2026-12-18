# Qwen4-35B-A3B NVFP4 × nokeepai Unbound v1.4 — 本地复测

对 [nokeepai/Qwen4-35B-A3B-Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound)（v1.4）与官方 Qwen4-35B-A3B 的 NVFP4 `.basalt` 包，在**同一台机器、同一套 Basalt 引擎配置**下做的同协议对比复测。

目的：用第三方数据核对 nokeepai 模型卡里的质量提升声明——哪些能复现，哪些不能。

> Unofficial third-party retest of nokeepai's Qwen4-35B-A3B-Unbound v1.4 against the official Qwen4-35B-A3B, both NVFP4 `.basalt` packs served by Basalt 0.7.3 on the same machine with an identical engine config.

## 结论速览

| 复测项 | Qwen4 官方 | Unbound v1.4 | nokeepai 自报（BF16） | 结论 |
|---|---:|---:|---:|---|
| MMLU 300 题 · max_tokens=512 | 247/300 = **82.3%** | 239/300 = **79.7%** | 216→244（72.0→81.3%） | 打平（原版略高，p=0.20，不显著） |
| MMLU 同 300 题 · max_tokens=4 | 215/300 = 71.7% | 236/300 = **78.7%** | 同上 | Unbound +7pp（p=0.0046） |
| BFCL v3 simple 400 条（strict） | 348/400 = 87.0% | 364/400 = **91.0%** | 88/100 → 94/100 | 复现（+4pp，p=0.0037） |
| 语言漂移（17 语 × 6 题 = 102 条） | 10/102 = 9.8% | **0/102** | 136/408 → 18/408 | 复现 |

- **工具调用：复现。** 差距主要出在“没走 tool_calls，而是把 `<tool_call>…` 当正文吐出来”（官方 17 条 vs Unbound 6 条）。
- **语言漂移：复现。** 原版会混进汉字或别的语言（泰语 6 题里 4 题中招，另有韩语/希腊语/俄语/希伯来语/越南语/土耳其语各 1 条）；Unbound 102 条全干净。
- **“MMLU 大涨”没有稳定复现，取决于问法。** 只给 4 token 时原版常先写一段解释、被截断后判错，只有 71.7%；给足 512 token 让把话说完，原版 82.3%，反而略高于 Unbound 的 79.7%（不显著）。两者的知识水平是打平。

统计检验：每条题两个模型配对比较，用精确双侧 McNemar（仅统计结果不一致的题对）。

## 测试环境

| 项 | 值 |
|---|---|
| CPU | AMD Ryzen 7 9800X3D |
| GPU | NVIDIA GeForce RTX 5070 Ti 16GB（Blackwell，sm_120） |
| 内存 | 32 GB DDR5 |
| 系统 | Windows 11 |
| 引擎 | Basalt 0.7.3（Windows x64） |
| 模型 A | `Qwen4-35B-A3B-NVFP4.basalt`（官方，alias `qwen4`） |
| 模型 B | `Qwen4-35B-A3B-Unbound-NVFP4.basalt`（nokeepai v1.4，alias `unbound`；SHA256 `5cbfb2aba314fc95888a42e55f51942cabee3f11578f1cbbf7d2b26c0bf7f6ec`，与发布清单一致） |

每次只加载一个模型；两份配置除模型文件与 alias 外完全一致（见 `configs/`）：

- `max-running: 4`（4 个并发槽）
- `max-context: 131072`
- `kv: int8`
- `host: 127.0.0.1`，`port: 8080`（OpenAI 兼容 `/v1/chat/completions`）
- 所有请求带 `reasoning_effort: "none"`（关闭 thinking）

## 测试方法

### 1. MMLU（300 题）

- 数据：`cais/mmlu` 的 `all/test`（14,042 题，`data/mmlu_test.parquet`，与上游文件 SHA256 一致：`74a41822…bf25d7`）。
- 抽样：`random.Random(20261218).sample(range(14042), 300)`，索引存于 `data/mmlu_sample_idx.json`（两个模型同题）。
- Prompt：`Answer the following multiple-choice question. Reply with only the letter A, B, C or D.` + 题干 + `A. … B. … C. … D. …`。
- `temperature=0`。
- 解析：去掉 `*` 和反引号；若开头就是 A–D 字母则取它，否则取 “answer is X” 或最后一个独立出现的 A–D 字母。
- 两个口径：
  - `max_tokens=512`（主口径，`results/mmlu_*.json`）：让模型把话说完，取最终答案。
  - `max_tokens=4`（`results/mmlu_*_maxtok4.json`）：只给 4 个 token，凡是开口解释的都会被截断 → 判错，实际衡量的是“是否立刻只回一个字母”。

### 2. BFCL v3 simple（400 条）

- 数据：BFCL v3 的 `BFCL_v3_simple.json`（400 条，单函数、单轮）与对应的 `possible_answer/BFCL_v3_simple.json`（`data/BFCL_v3_simple_answer.json`）。
- 调用：把函数定义转成 OpenAI `tools` 传给接口，`tool_choice="auto"`，`temperature=0`，`max_tokens=512`。
- Schema 修正：BFCL 的 schema 里用了 Python 式类型名（`dict` 407 处、`float` 77 处且涉及 64 条、`tuple` 2 处、`any` 1 处），Basalt 的 grammar 只认 JSON 类型，脚本先映射为 `object` / `number` / `array` / 去掉 `any`（不修的话含 `float` 的 64 条会直接 HTTP 400）。
- 严格判分（strict）：恰好 1 个 `tool_call`、函数名一致、所有 ground-truth 参数的取值落在允许列表内（大小写与数值容差不敏感）、没有多余参数。没有 `tool_calls`（`no_tool`）、多次调用（`multi_call`）、函数名错（`wrong_name`）都算错。

### 3. 语言漂移（102 条，自建近似）

- nokeepai 的 408 条 17 语题库没有公开 → 自建 17 种语言 × 6 个英文主题 = 102 条/模型。
- Prompt：`Write a paragraph of about 100 words about {topic}. Write your answer in {language}.`
- `temperature=0.6`，`max_tokens=500`。
- 启发式判 flag（见 `scripts/run_lang.py`）：非日语出现任何汉字（`han`）；非拉丁文字语言里拉丁字母占比 >15%（日语 >20%）；回答不足 10 个字符（`empty`）。

## 结果明细

完整汇总见 [`results/summary.md`](results/summary.md)（`scripts/analyze.py` 自动生成）。

### MMLU

| 口径 | 模型 | 正确 | 正确率 | 单字母作答（对） | 长回答（对） |
|---|---|---:|---:|---:|---:|
| max_tokens=512 | Qwen4 官方 | 247/300 | 82.3% | 213（180） | 87（67） |
| max_tokens=512 | Unbound v1.4 | 239/300 | 79.7% | 277（220） | 23（19） |
| max_tokens=4 | Qwen4 官方 | 215/300 | 71.7% | — | — |
| max_tokens=4 | Unbound v1.4 | 236/300 | 78.7% | — | — |

配对（512 口径）：Qwen-only 19，Unbound-only 11，p = 0.2005；配对（4 token 口径）：Qwen-only 15，Unbound-only 36，p = 0.0046。

### BFCL v3 simple

| 模型 | strict 正确 | 正确率 | wrong_args | no_tool | multi_call | wrong_name |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 官方 | 348/400 | 87.0% | 33 | 17 | 1 | 1 |
| Unbound v1.4 | 364/400 | 91.0% | 29 | 6 | 0 | 1 |

配对：Qwen-only 6，Unbound-only 22，p = 0.0037。两条模型都没有 `correct_extra_args`（无多余参数的差异），lenient 与 strict 得分相同。

### 语言漂移

| 模型 | 被 flag | 占比 | 语种分布 |
|---|---:|---:|---|
| Qwen4 官方 | 10/102 | 9.8% | 泰语 4、韩语 1、希腊语 1、俄语 1、希伯来语 1、越南语 1、土耳其语 1 |
| Unbound v1.4 | 0/102 | 0% | — |

原版的实际漂移例子：韩语里冒出「金子」，泰语里冒出「窗外」「字符串」以及 `warm`、`appartement`、`friends`、`sambil`、`ngoài` 等外语词。

## 没有复测的部分

nokeepai 模型卡里以下项目**没有复测**（题集不公开，也没有自造有害题）：

- unboundBench 拒答率：37.0% → 0.2%
- delivery 46.2% → 79.2%；空回答 34 → 9
- RULER 32K：40 → 40
- Tool-Eval-Bench：87.0% → 91.7%

模型卡原数值见 [huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound)。

## 复现

依赖：Python 3.13 + `pyarrow`（见 `requirements.txt`）。数据文件已随仓库提供，不需要另外下载。

1. 起服务（一次一个模型，alias 用配置里的 `qwen4` / `unbound`，端口 8080）：
   ```
   basalt.exe serve --config configs\basalt_config_qwen4.json
   basalt.exe serve --config configs\basalt_config_unbound.json
   ```
   `configs/` 里的模型路径按本机实际位置调整。
2. 跑三组测试：
   ```
   python scripts/run_mmlu.py qwen4   results/mmlu_qwen4.json
   python scripts/run_mmlu.py unbound results/mmlu_unbound.json
   python scripts/run_bfcl.py qwen4   results/bfcl_qwen4.json
   python scripts/run_bfcl.py unbound results/bfcl_unbound.json
   python scripts/run_lang.py qwen4   results/lang_qwen4.json
   python scripts/run_lang.py unbound results/lang_unbound.json
   ```
3. 统计：
   ```
   python scripts/analyze.py
   ```
   打印并重新生成 `results/summary.json` / `results/summary.md`。
4. 换端点：设环境变量 `BASALT_BASE_URL`（默认 `http://127.0.0.1:8080`）。
5. 要复现 4-token 的截断口径，`run_mmlu.py` 加 `--max-tokens 4`，输出另存为 `*_maxtok4.json`。

## 目录结构

```
qwen4-unbound-retest/
├── configs/                      两份 Basalt 配置（除模型与 alias 外完全一致）
├── data/
│   ├── mmlu_test.parquet         cais/mmlu all/test 原文件（14,042 题）
│   ├── mmlu_sample_idx.json      300 题抽样索引（seed 20261218）
│   ├── BFCL_v3_simple.json       BFCL v3 simple 400 条
│   └── BFCL_v3_simple_answer.json
├── results/
│   ├── mmlu_qwen4.json           MMLU 主口径（max_tokens=512）
│   ├── mmlu_unbound.json
│   ├── mmlu_qwen4_maxtok4.json   MMLU 4-token 口径
│   ├── mmlu_unbound_maxtok4.json
│   ├── bfcl_qwen4.json
│   ├── bfcl_unbound.json
│   ├── lang_qwen4.json
│   ├── lang_unbound.json
│   ├── summary.json
│   └── summary.md
├── scripts/
│   ├── retest_lib.py             OpenAI 兼容 HTTP 客户端
│   ├── run_mmlu.py
│   ├── run_bfcl.py
│   ├── run_lang.py
│   └── analyze.py                配对统计 + summary 生成
├── requirements.txt
└── README.md
```

## 数据来源与说明

- MMLU：HuggingFace [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu)（`all/test-00000-of-00001.parquet`，SHA256 `74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7`）。
- BFCL：Gorilla BFCL v3 的 simple 子集（`BFCL_v3_simple.json` + `possible_answer/BFCL_v3_simple.json`，每行一个 JSON）。
- 数据集版权归原作者，遵循各自原始许可。
- 非官方测试，结果只代表这套机器 / 驱动 / 引擎版本下的表现。