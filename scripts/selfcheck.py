"""仓库自检：数据齐备性 + 结果文件齐备性 + 打印关键指标（供与 README / 论文人工核对）。"""
from __future__ import annotations

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "experiments", "out")

REQUIRED_DATA = [
    "preds_hak_Hani_csc_rag_full_noise30.jsonl",
    "preds_hak_Hani_csc_rag_no_rerank_noise30.jsonl",
    "preds_hak_Hani_csc_rag_no_verifier_noise30.jsonl",
    "preds_hak_Hani_monolingual_rag_noise30.jsonl",
    "preds_hak_Hani_native_llm_noise30.jsonl",
    "preds_hak_Hani_vanilla_xrag_noise30.jsonl",
    "corpus_zh_eval_noise30.jsonl",
    "corpus_zh_eval_noise00.jsonl",
    "corpus_zh_eval_noise50.jsonl",
    "qa_hak_Hani_test.jsonl",
    "summary.json",
]
REQUIRED_OUT = [
    "exp1_path_search.json",
    "exp2_calibration.json",
    "exp3_decision.json",
    "sensitivity_all_claims.json",
    "neg_result_doc_graph.json",
    "samples_full.csv",
    "path_examples.json",
]
REQUIRED_FIG = [
    "fig1_signal_auroc.png",
    "fig2_reliability.png",
    "fig3_risk_coverage.png",
    "fig4_policies.png",
    "fig5_support_hist.png",
]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ok = True
    print("== 数据 ==")
    for name in REQUIRED_DATA:
        p = os.path.join(DATA, name)
        if os.path.exists(p):
            print(f"  [OK]   {name:52s} {os.path.getsize(p)/1024:8.1f} KB  {sha256(p)[:12]}")
        else:
            ok = False
            print(f"  [MISS] {name}")
    print("== 实验结果 ==")
    for name in REQUIRED_OUT:
        p = os.path.join(OUT, name)
        if os.path.exists(p):
            print(f"  [OK]   {name}")
        else:
            ok = False
            print(f"  [MISS] {name}（先跑 python scripts/run_all.py）")
    print("== 图 ==")
    for name in REQUIRED_FIG:
        p = os.path.join(ROOT, "figures", name)
        if os.path.exists(p):
            print(f"  [OK]   {name}")
        else:
            ok = False
            print(f"  [MISS] {name}（先跑 python scripts/make_figures.py）")

    if ok:
        e1 = json.load(open(os.path.join(OUT, "exp1_path_search.json"), encoding="utf-8"))
        e2 = json.load(open(os.path.join(OUT, "exp2_calibration.json"), encoding="utf-8"))
        e3 = json.load(open(os.path.join(OUT, "exp3_decision.json"), encoding="utf-8"))
        print("== 关键指标摘要（与 README / 论文第 4 章人工核对用） ==")
        au = {r["key"]: r["auroc"] for r in e1["auroc_table"]}
        print("  NLI v_overall AUROC :", au["v_overall"])
        print("  A* 支撑度 AUROC(主)  :", au["support_min"])
        print("  A* 支撑度 AUROC(含元说明):", au["support_min_all"])
        print("  B0 ECE / Brier      :", round(e2["metrics"]["B0_v_overall"]["ece"], 4), "/",
              round(e2["metrics"]["B0_v_overall"]["brier"], 4))
        print("  M1 ECE / Brier      :", round(e2["metrics"]["M1_calib_nli_primary"]["ece"], 4),
              "/", round(e2["metrics"]["M1_calib_nli_primary"]["brier"], 4))
        print("  P2 覆盖率 / 误答率   :", round(e3["P2_five_level_decision"]["coverage"], 4),
              "/", round(e3["P2_five_level_decision"]["wrong_rate_when_answering"], 4))
        print("  AURC 融合 / NLI     :", round(e3["aurc"]["fused"], 4), "/", round(e3["aurc"]["nli_verifier"], 4))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
