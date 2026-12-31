# trust-rag：低资源语言检索增强推理的「证据路径 · 置信度校准 · 显式弃权」

> 仓库地址：<https://github.com/linke12331/trust-rag>　·　克隆：`git clone https://github.com/linke12331/trust-rag.git`

面向 `hak_Hani`（客家话，ISO 639-3: `hak`）低资源方言问答场景：在既有 **CSC-RAG**
（对比式语义约束检索增强生成）之上，补齐"**答案到底可不可信**"这一环。

本仓库为《人工智能》期末课程论文的**新增模块与离线评测**部分：
不改动 CSC-RAG 的三个骨干模块（双言对比编码器 / 对比重排 / NLI 校验），
只在 CPU 上用 numpy 复算逐题结果，新增三个可独立运行的模块：

| 模块 | 位置 | 作用 |
|---|---|---|
| ① 陈述级证据路径搜索 | `src/trustrag/evidence.py` | 把原子陈述 `c` 映射到证据句路径 `s₁ →(桥接) s₂ → 文档`，用 **A\*/MCTS** 求最大支撑路径 |
| ② 置信度校准 | `src/trustrag/calibration.py` | **Tukey 幂变换 + Top-K 统计矩迁移 + logistic 标定**，把"可信度"变成校准概率 `p_hat` |
| ③ 五档决策码 + 显式弃权 | `src/trustrag/decision.py` | 三路信号**秩融合**后输出 CONFIRMED / SUPPORTED / UNCERTAIN_ONLY / CONFLICTING / FORCED_ANSWER / ABSTAIN |

> 为什么需要它们：CSC-RAG 的 NLI 校验分把幻觉率压到 0.00%，但**与答案正确性的
> AUROC 只有 0.58–0.61**，且分数集中在 0.85–0.95（平均 0.857 > 实际正确率 0.764）
> ——"很自信"和"答对了"是两件事。

## 一键复现

只需 Python ≥ 3.10 与 numpy（出图另需 matplotlib）：

```bash
pip install -r requirements.txt
python scripts/run_all.py        # 三组实验，产出 experiments/out/*.json 与 samples_full.csv
python scripts/make_figures.py   # 五张 300-DPI 论文图 → figures/
python scripts/build_dashboard.py  # 离线交互看板 → dashboard/index.html
python scripts/selfcheck.py      # 数据齐备性与指标自检
```

无 GPU、无预训练权重、无 LLM API Key，全流程约 1 秒。

## 数据（`data/`，均来自 CSC-RAG 交付包，未修改）

| 文件 | 内容 |
|---|---|
| `preds_hak_Hani_csc_rag_full_noise30.jsonl` | 主系统 246 题逐题结果（检索候选、保留证据、陈述、校验分、Judge 判定） |
| `preds_hak_Hani_*_noise30.jsonl` | 其余 5 组对照方法（原生 LLM / 单语 RAG / 跨方言 RAG / 去重排 / 去校验） |
| `corpus_zh_eval_noise30.jsonl` | 30% 噪声的普通话知识库（255 篇，含 `is_noise` 标记） |
| `corpus_zh_eval_noise00/50.jsonl` | 0% / 50% 噪声知识库 |
| `qa_hak_Hani_test.jsonl` | 测试集：方言问题、普通话问题、gold 答案与 gold 文档 |
| `summary.json`, `main_comparison.csv` | CSC-RAG 原始汇总指标（用于对照） |

## 实测结果（246 题，30% 噪声，5 折交叉拟合 out-of-fold）

### ① 证据路径搜索：信号判别力（AUROC，预测"答案是否正确"）

| 信号 | AUROC |
|---|---:|
| NLI 校验分 `v_overall`（现状） | 0.577 |
| NLI 校验分 `v_min`（现状） | 0.612 |
| 文档级词面覆盖（扁平，消融） | 0.798 |
| 句子级 1-hop 支撑（消融） | 0.800 |
| **A\* ≤2 跳证据路径（本模块）** | 0.796 |
| MCTS 证据路径（对照） | 0.796 |

- A\* 与 MCTS 判别力相同（0.796），但 A\* 平均扩展 **14.7** 节点 vs MCTS **167.4**，平均耗时 0.14 ms vs 0.55 ms；
- 98.8% 的原子陈述能找到支撑路径；344 条陈述中 **65 条（18.9%）**靠桥接跳获得更高支撑；
- 结论要如实写：**判别力来自"陈述是否被证据覆盖"，不来自跳数**（1-hop ≈ 2-hop），
  多跳的价值在**可定位、可解释的证据链**（用于模块②③的特征与人工复核）。

### ② 置信度校准（ECE / Brier / log-loss / AUROC）

| 配置 | ECE | Brier | log-loss | AUROC |
|---|---:|---:|---:|---:|
| B0 现状：`v_overall` 直接当置信度 | 0.107 | 0.185 | 1.084 | 0.577 |
| B1 现状：`v_min` | 0.098 | 0.181 | 1.066 | 0.612 |
| B2 仅 Tukey 幂变换 | 0.104 | 0.193 | 0.883 | 0.577 |
| B3 仅证据支撑度（未校准） | 0.361 | 0.270 | 1.042 | 0.796 |
| **M1 本模块（NLI 为主分数 + 支撑度等特征）** | **0.088** | **0.151** | **0.498** | **0.764** |
| M2 本模块（支撑度为主分数） | 0.163 | 0.186 | 0.627 | 0.725 |

- M1 相对 B0：ECE −17.4%、Brier −18.3%、log-loss −54.0%、AUROC +0.187；
- 反面结果也保留：把支撑度直接当主分数（M2/B3）会**过校准失败**——刻度修正不能替代判别力，
  这与小样本那次的"校准收益存在 shot 依赖与负迁移边界"一致。

### ③ 五档决策码 + 显式弃权

| 策略 | 覆盖率 | 作答准确率 | 作答时误答率 | 净收益（对+1/错−2） |
|---|---:|---:|---:|---:|
| P0 系统原样（仅 3 例保守拒答） | 0.988 | 0.774 | **0.226** | — |
| P1 校验分阈值弃权（τ=0.90，最优） | 0.520 | 0.836 | 0.164 | — |
| **P2 五档决策 + 显式弃权** | **0.728** | **0.883** | **0.117** | **+116** |

- 决策码分布：CONFIRMED 88 / SUPPORTED 91 / CONFLICTING 48 / UNCERTAIN_ONLY 4 / ABSTAIN 15；
- 风险-覆盖 AURC：NLI 0.219 → 校准概率 0.112 ≈ 支撑度 0.112 → **秩融合 0.102**（融合最好）；
- "应暂缓"分析集（gold 证据未被保留或无证据，共 4 例，**仅用于评测**）：
  原样作答误答率 1.000、校验分阈值 1.000、五档决策 **0.000**（4 例全部不答）。

## 目录结构

```
trust-rag/
├─ data/                     评测数据（CSC-RAG 交付包子集）
├─ src/trustrag/
│   ├─ text.py               字符 bigram 分词 + BM25
│   ├─ evidence.py           模块①：陈述级证据图 + A*/MCTS 路径搜索
│   ├─ calibration.py        模块②：Tukey 幂变换 + Top-K 矩迁移 + logistic
│   ├─ decision.py           模块③：秩融合 + 五档决策码 + 弃权
│   └─ metrics.py            AUROC / ECE / Brier / 风险-覆盖 / AURC
├─ scripts/
│   ├─ run_all.py            三组实验一键运行
│   ├─ make_figures.py       五张论文用图
│   ├─ build_dashboard.py    生成离线交互看板
│   ├─ make_demo_video.py    生成 ≤60 秒 DEMO 视频（需 edge-tts + imageio-ffmpeg）
│   └─ selfcheck.py          数据与指标自检
├─ dashboard/index.html      离线交互看板（指标卡 + 图 1–5 + 246 题可筛选案例表）
├─ experiments/out/          实验结果（json / csv）与证据路径样例
├─ figures/                  图 1–5（300 DPI）
└─ docs/DEMO脚本_60s.md       ≤60 秒 DEMO 录屏脚本（课程要求）
```


## 论文与交付物

| 文件 | 说明 |
|---|---|
| `docs/202425220211_梁焯毅_面向低资源汉语方言的可信检索增强推理.docx` | 期末课程论文（Word，按课程模版六章结构） |
| `docs/202425220211_梁焯毅_面向低资源汉语方言的可信检索增强推理.pdf` | 同一论文的 PDF |
| `docs/202425220211_梁焯毅_面向低资源汉语方言的可信检索增强推理.doc` | 同一论文的 Word 97-2003 版本（按命名要求 `学号_姓名_论文名.doc` 备一份） |
| `docs/202425220211_梁焯毅_DEMO.mp4` + `docs/DEMO_字幕.srt` | 项目运行 DEMO 视频（57.7 s / 1080p / 6 分镜 / AI 旁白 + 字幕） |
| `docs/结果摘要.md` | 论文第 4 章表 1–3（由实验 json 自动汇总） |
| `docs/案例_证据路径.md` | 正 / 误两例的证据链 case study |
| `CREDITS.md` | 小组前期基础与本人新增工作的边界声明 |
| `scripts/selfcheck.py` | 数据齐备性 + 关键指标自检 |

提交要求（《人工智能》期末课程论文）：文件命名 `学号_姓名_论文名.doc`，1 月 10 日前在学习通提交；
另外需在答题卡给出 GitHub 仓库链接，并录制 ≤1 分钟项目运行 DEMO。

## 引用与来源

- 骨干系统：CSC-RAG（低资源汉语方言对比式语义约束检索增强生成框架），课程小组前期成果；
- 方法迁移来源：同课程"小样本图像分类特征分布校准"（Tukey 幂变换 + Top-K 基类统计矩迁移）
  与"计算机故障诊断确定性/不确定性混合推理"（定域—定序—定策、五档决策码、显式弃权）；
- 评测数据母本：`facebook/belebele`（`zho_Hans`）经客家话词典规范改写。
