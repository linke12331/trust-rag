"""由 experiments/out/*.json 生成 docs/结果摘要.md 与 docs/案例_证据路径.md。"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "experiments", "out")
DOCS = os.path.join(ROOT, "docs")

from trustrag.evidence import sample_support  # noqa: E402


def load(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summary_md() -> None:
    e1 = load("exp1_path_search.json")
    e2 = load("exp2_calibration.json")
    e3 = load("exp3_decision.json")
    se = load("sensitivity_all_claims.json")
    cost = e1["cost"]
    L = []
    L.append("# 新增模块①②③ 实测结果（论文第 4 章可直接引用）\n")
    L.append("数据：246 题客家话测试集、30% 噪声知识库（255 篇，噪声占 23.1%）；"
             "校准指标为 5 折交叉拟合 out-of-fold。\n")
    L.append("统计口径：主口径沿用骨干 CSC-RAG 校验器的豁免规则，剔除 36 条"
             "「信息不足 / 无法确定」元说明陈述，只用 308 条实质陈述；"
             "含元说明的口径列在各表最后一两行（敏感性）。\n")
    L.append("## 表 1 证据信号判别力（AUROC，预测「答案是否正确」）\n")
    L.append("| 信号 | AUROC |\n|---|---:|")
    for r in e1["auroc_table"]:
        L.append(f"| {r['signal']} | {r['auroc']:.4f} |")
    L.append("\n搜索成本：\n")
    L.append("```\n" + json.dumps(cost, ensure_ascii=False, indent=1) + "\n```\n")
    L.append("## 表 2 置信度校准\n")
    L.append("| 配置 | ECE | Brier | log-loss | AUROC | mean_conf | acc |\n"
             "|---|---:|---:|---:|---:|---:|---:|")
    for k, v in e2["metrics"].items():
        L.append(f"| {k} | {v['ece']:.4f} | {v['brier']:.4f} | {v['log_loss']:.4f} | "
                 f"{v['auroc']:.4f} | {v['mean_conf']:.4f} | {v['acc']:.4f} |")
    p0 = e3["P0_no_abstention"]
    p1 = e3["P1_verifier_threshold"]
    p2 = e3["P2_five_level_decision"]
    L.append("\n## 表 3 决策策略对比（主口径）\n")
    L.append("| 策略 | 覆盖率 | 作答准确率 | 作答时误答率 | 净收益 |\n|---|---:|---:|---:|---:|")
    L.append(f"| P0 系统原样（{p0['answered']} 作答 + {p0['system_abstained']} 拒答） | "
             f"{p0['coverage']:.4f} | {p0['answer_accuracy']:.4f} | "
             f"{p0['wrong_rate_when_answering']:.4f} | {p0['net_value']} |")
    L.append(f"| P1 校验分阈值（τ={p1['tau']}，τ 在测试集上扫描） | {p1['coverage']:.4f} | "
             f"{p1['answer_accuracy']:.4f} | {p1['wrong_rate_when_answering']:.4f} | "
             f"{int(p1['answer_accuracy']*p1['answered'] - 2*(1-p1['answer_accuracy'])*p1['answered'])} |")
    L.append(f"| P2 五档决策 + 显式弃权 | {p2['coverage']:.4f} | {p2['answer_accuracy']:.4f} | "
             f"{p2['wrong_rate_when_answering']:.4f} | {int(p2['net_value'])} |")
    L.append("\n决策码分布：" + json.dumps(e3["code_distribution"], ensure_ascii=False))
    L.append("\n风险-覆盖 AURC：" + json.dumps(e3["aurc"], ensure_ascii=False))
    L.append("\n应暂缓分析集：" + json.dumps(e3["should_defer"], ensure_ascii=False))
    L.append("\n## 敏感性口径（含 36 条元说明陈述）\n")
    sm = se["exp2"]["M1_calib_nli_primary"]
    sp2 = se["exp3"]["P2_five_level_decision"]
    L.append(f"- M1 校准：ECE {sm['ece']:.4f} / Brier {sm['brier']:.4f} / "
             f"log-loss {sm['log_loss']:.4f} / AUROC {sm['auroc']:.4f}")
    L.append(f"- P2 决策：覆盖率 {sp2['coverage']:.4f} / 准确率 {sp2['answer_accuracy']:.4f} / "
             f"误答率 {sp2['wrong_rate_when_answering']:.4f} / 净收益 {int(sp2['net_value'])}")
    L.append("- 决策码：" + json.dumps(se["exp3"]["code_distribution"], ensure_ascii=False))
    L.append("- AURC：" + json.dumps(se["exp3"]["aurc"], ensure_ascii=False))
    L.append("\n> 结论：把元说明陈述计入支撑度会让 AUROC 从 0.643 虚高到 0.796，"
             "因为这类文本几乎只出现在拒答样本里，而拒答会被 Judge 判为未答对。\n")
    with open(os.path.join(DOCS, "结果摘要.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("写出 docs/结果摘要.md")


def case_md() -> None:
    preds = {r["sample_id"]: r for r in
             load_jsonl(os.path.join(ROOT, "data", "preds_hak_Hani_csc_rag_full_noise30.jsonl"))}
    corpus = {d["doc_id"]: d["text"] for d in
              load_jsonl(os.path.join(ROOT, "data", "corpus_zh_eval_noise30.jsonl"))}
    L = ["# 案例：证据路径与决策码（主口径：剔除元说明陈述）\n",
         "> 由 scripts/make_docs.py 自动生成，可直接进论文 4.7 节。\n"]
    for sid in ("hak_Hani_0014_test", "hak_Hani_0013_test"):
        r = preds[sid]
        va = r.get("verifier_after") or {}
        reps = va.get("claim_reports", [])
        sub = [c for c in reps if not c.get("exempt_meta_statement", False)]
        texts = [(d, corpus.get(d, "")) for d in r["used_doc_ids"]]
        s = sample_support([c["claim"] for c in sub], texts, "astar")
        L.append(f"## {sid}（judge_fact_acc={r['judge_fact_acc']}，"
                 f"NLI v_overall={va.get('overall_score', float('nan')):.3f}，"
                 f"support_min={s.support_min:.3f}）\n")
        L.append(f"- 方言问题：{r['question']}")
        L.append(f"- 普通话问题：{r['question_zh']}")
        L.append(f"- gold 答案：{r['gold_answer_zh']}")
        L.append(f"- 模型答案：{r['final_answer']}")
        L.append(f"- 保留证据文档：{r['used_doc_ids']}")
        L.append(f"- 陈述共 {len(reps)} 条（实质 {len(sub)} 条，"
                 f"元说明豁免 {len(reps) - len(sub)} 条）：")
        pc_iter = iter(s.per_claim)
        for c in reps:
            if c.get("exempt_meta_statement"):
                L.append(f"  - 陈述（元说明，骨干校验器豁免，不计入支撑度）：{c['claim']}")
                continue
            pc = next(pc_iter)
            L.append(f"  - 陈述：{c['claim']}")
            L.append(f"    · 支撑度 {pc['support']:.3f}，跳数 {pc['hops']}，路径文档 {pc['path_docs']}")
            for t in pc["path_text"][:2]:
                L.append(f"    · 支撑句：{t[:140]}")
        L.append("")
    with open(os.path.join(DOCS, "案例_证据路径.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("写出 docs/案例_证据路径.md")


if __name__ == "__main__":
    summary_md()
    case_md()
