"""新增模块①②③ 的离线评测入口。

只依赖 numpy：不加载编码器/重排器/校验器权重，不调用任何 LLM API。
所有指标都由随包的逐题预测 jsonl 与语料 jsonl 现算，可一键复现。

用法：
    python scripts/run_all.py            # 跑全部三组实验并写出 CSV/JSON
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from trustrag.calibration import (  # noqa: E402
    ScoreCalibrator,
    calibration_report,
    cross_fit_proba,
    fit_tukey_lambda,
    tukey_transform,
)
from trustrag.decision import (  # noqa: E402
    DecisionPolicy,
    apply_policy,
    decision_value,
    fused_score,
)
from trustrag.evidence import HOP_PENALTY, sample_support  # noqa: E402
from trustrag.metrics import auroc, risk_coverage  # noqa: E402
from trustrag.text import tokenize  # noqa: E402

DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "experiments", "out")
os.makedirs(OUT, exist_ok=True)


def load_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_samples():
    rows = load_jsonl(os.path.join(DATA, "preds_hak_Hani_csc_rag_full_noise30.jsonl"))
    corpus = {d["doc_id"]: d for d in load_jsonl(os.path.join(DATA, "corpus_zh_eval_noise30.jsonl"))}
    samples = []
    for r in rows:
        va = r.get("verifier_after") or {}
        claims = [c["claim"] for c in va.get("claim_reports", [])] if va else []
        used = list(r.get("used_doc_ids", []))
        doc_texts = [(d, corpus.get(d, {}).get("text", "")) for d in used]

        # ---- 模块①：证据路径搜索（A*、MCTS）与三级消融基线 ----
        a = sample_support(claims, doc_texts, "astar")
        m = sample_support(claims, doc_texts, "mcts")
        a1 = a_1hop(claims, doc_texts)
        doc_cov = doc_level_coverage(claims, doc_texts)

        samples.append(
            {
                "sample_id": r["sample_id"],
                "y": int(r["judge_fact_acc"]),
                "hallucinated": int(r["judge_hallucinated"]),
                "system_abstained": int(bool(r["abstained"])),
                "n_used": len(used),
                "has_evidence": int(len(used) > 0),
                "gold_used": int(r["gold_doc_id_zh"] in used),
                "n_claims": len(claims),
                "ans_len": len(r.get("final_answer", "")),
                "v_overall": float(va.get("overall_score", 0.0)) if va else 0.0,
                "v_min": float(va.get("min_claim_score", 0.0)) if va else 0.0,
                "v_mean": float(va.get("mean_claim_score", 0.0)) if va else 0.0,
                "support_min": a.support_min,
                "support_mean": a.support_mean,
                "support_min_1hop": a1.support_min,
                "support_mean_1hop": a1.support_mean,
                "bridged_claims": int(a.n_support_paths),
                "claims_gaining_by_bridge": sum(
                    1 for x, y2 in zip(a1.per_claim, a.per_claim) if y2["support"] > x["support"] + 1e-9
                ),
                "doc_cov_min": doc_cov,
                "support_min_mcts": m.support_min,
                "mean_expansions_astar": a.mean_expansions,
                "mean_expansions_mcts": m.mean_expansions,
                "elapsed_ms_astar": a.elapsed_ms,
                "elapsed_ms_mcts": m.elapsed_ms,
                "mean_hops_astar": a.mean_hops,
                "n_support_paths": a.n_support_paths,
                "paths": a.per_claim,
            }
        )
    return samples


def a_1hop(claims, doc_texts):
    """消融：只允许 1 跳（句子级直接支撑，不做桥接扩展）。"""
    return sample_support(claims, doc_texts, "astar", hop_penalty=HOP_PENALTY, max_hops=0)


def doc_level_coverage(claims, doc_texts) -> float:
    """消融：扁平文档级覆盖（不做句子级路径，对应"只看整篇文档"的朴素做法）。"""
    if not claims:
        return 0.0
    ev = set()
    for _, t in doc_texts:
        ev |= set(tokenize(t))
    covs = []
    for c in claims:
        ct = set(tokenize(c))
        covs.append(len(ct & ev) / max(1, len(ct)))
    return float(np.min(covs)) if covs else 0.0


# ---------------------------------------------------------------------- #
def exp1(samples) -> Dict:
    y = np.array([s["y"] for s in samples])
    table = []
    for name, key in [
        ("NLI 校验分 v_min（现状）", "v_min"),
        ("NLI 校验分 v_overall（现状）", "v_overall"),
        ("文档级词面覆盖（扁平）", "doc_cov_min"),
        ("句子级 1-hop 支撑（消融）", "support_min_1hop"),
        ("A* ≤2 跳证据路径（本模块）", "support_min"),
        ("MCTS 证据路径（对照）", "support_min_mcts"),
    ]:
        vals = [s[key] for s in samples]
        table.append({"signal": name, "key": key, "auroc": round(auroc(vals, y), 4)})

    cost = {
        "astar_mean_expansions": round(float(np.mean([s["mean_expansions_astar"] for s in samples])), 2),
        "mcts_mean_expansions": round(float(np.mean([s["mean_expansions_mcts"] for s in samples])), 2),
        "astar_mean_ms": round(float(np.mean([s["elapsed_ms_astar"] for s in samples])), 3),
        "mcts_mean_ms": round(float(np.mean([s["elapsed_ms_mcts"] for s in samples])), 3),
        "astar_mean_hops": round(float(np.mean([s["mean_hops_astar"] for s in samples])), 3),
        "support_path_rate": round(float(np.mean([s["n_support_paths"] > 0 for s in samples])), 4),
        "mean_support_min_1hop": round(float(np.mean([s["support_min_1hop"] for s in samples])), 4),
        "mean_support_min_astar": round(float(np.mean([s["support_min"] for s in samples])), 4),
        "mean_support_mean_1hop": round(float(np.mean([s["support_mean_1hop"] for s in samples])), 4),
        "mean_support_mean_astar": round(float(np.mean([s["support_mean"] for s in samples])), 4),
        "claims_total": int(sum(s["n_claims"] for s in samples)),
        "claims_gaining_by_bridge": int(sum(s["claims_gaining_by_bridge"] for s in samples)),
    }
    return {"auroc_table": table, "cost": cost}


# ---------------------------------------------------------------------- #
def exp2(samples) -> Dict:
    """置信度校准：5 折交叉拟合的 out-of-fold 结果。"""
    y = np.array([s["y"] for s in samples], dtype=float)
    X_full = np.array(
        [
            [s["v_overall"], s["support_min"], s["n_claims"], s["ans_len"], s["has_evidence"]]
            for s in samples
        ],
        dtype=float,
    )
    X_support = np.array(
        [
            [s["support_min"], s["v_min"], s["n_claims"], s["ans_len"], s["has_evidence"]]
            for s in samples
        ],
        dtype=float,
    )

    results = {}

    # B0 / B1：现状信号直接当置信度
    for name, key in [("B0_v_overall", "v_overall"), ("B1_v_min", "v_min")]:
        conf = np.array([s[key] for s in samples], dtype=float)
        results[name] = calibration_report(conf, y)

    # B2：仅做 Tukey 幂变换（单一信号的刻度修正），λ 用交叉拟合
    raw = X_full[:, 0].copy()
    conf_tukey = np.zeros_like(raw)
    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(len(y)), 5)
    for i in range(5):
        test = folds[i]
        train = np.concatenate([folds[j] for j in range(5) if j != i])
        lam = fit_tukey_lambda(raw[train])
        z = tukey_transform(raw[test], lam)
        zt = tukey_transform(raw[train], lam)
        conf_tukey[test] = (z - zt.min()) / (zt.max() - zt.min() + 1e-8)
    results["B2_tukey_only"] = calibration_report(conf_tukey, y)

    # B3：仅用证据支撑度当置信度（未校准）
    results["B3_support_only"] = calibration_report(X_support[:, 0], y)

    # M1：完整校准链（Tukey + Top-K 矩迁移 + logistic），主分数 = NLI v_overall
    p_main = cross_fit_proba(X_full, y, n_splits=5, seed=42)
    results["M1_calib_nli_primary"] = calibration_report(p_main, y)

    # M2：完整校准链，主分数 = 证据支撑度（本模块推荐配置）
    p_sup = cross_fit_proba(X_support, y, n_splits=5, seed=42)
    results["M2_calib_support_primary"] = calibration_report(p_sup, y)

    # 可靠性曲线（用于出图）
    curves = {}
    for name, conf in [
        ("B0_v_overall", np.array([s["v_overall"] for s in samples])),
        ("M1_calib_nli_primary", p_main),
        ("M2_calib_support_primary", p_sup),
    ]:
        rc = []
        edges = np.linspace(0, 1, 11)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
            if m.any():
                rc.append([float(conf[m].mean()), float(y[m].mean()), int(m.sum())])
        curves[name] = rc

    return {
        "metrics": results,
        "reliability_curves": curves,
        "oof_prob": p_sup.tolist(),
        "oof_prob_main": p_main.tolist(),
    }


# ---------------------------------------------------------------------- #
def exp3(samples, oof_prob) -> Dict:
    """五档决策码 + 显式弃权。"""
    y = np.array([s["y"] for s in samples], dtype=int)
    prob = np.asarray(oof_prob, dtype=float)
    support = np.array([s["support_min"] for s in samples], dtype=float)
    n_claims = np.array([s["n_claims"] for s in samples], dtype=int)
    has_ev = np.array([s["has_evidence"] for s in samples], dtype=bool)
    nli = np.array([s["v_min"] for s in samples], dtype=float)

    policy = DecisionPolicy()
    codes = apply_policy(prob, support, n_claims, has_ev, policy)
    fused = fused_score(support, prob, nli)

    out: Dict[str, object] = {}

    # (1) 现状：系统不弃权（除 3 例保守拒答），直接作答
    n_abstain_system = int(sum(s["system_abstained"] for s in samples))
    answered_sys = np.array([s["system_abstained"] == 0 for s in samples])
    out["P0_no_abstention"] = {
        "coverage": float(answered_sys.mean()),
        "answer_accuracy": float(y[answered_sys].mean()),
        "wrong_rate_when_answering": float(1 - y[answered_sys].mean()),
        "system_abstained": n_abstain_system,
    }

    # (2) verifier 阈值弃权（把 NLI 分数当置信度，扫阈值取最优）
    best = None
    for tau in np.round(np.arange(0.3, 1.0, 0.05), 2):
        answered = nli >= tau
        cov = float(answered.mean())
        if answered.sum() == 0:
            continue
        wr = float(1 - y[answered].mean())
        rec = {"tau": float(tau), "coverage": cov, "wrong_rate_when_answering": wr,
               "answer_accuracy": float(y[answered].mean())}
        if best is None or rec["net_value" if False else "answer_accuracy"] > best["answer_accuracy"]:
            best = rec
    out["P1_verifier_threshold"] = best or {}

    # (3) 本模块：五档决策码 + 显式弃权
    dv = decision_value(codes, y, policy)
    out["P2_five_level_decision"] = dv
    out["code_distribution"] = {c: codes.count(c) for c in sorted(set(codes))}

    # (4) 风险-覆盖曲线（按校准概率/支撑度/融合分排序自动弃权）
    rc_prob = risk_coverage(prob, y)
    rc_support = risk_coverage(support, y)
    rc_fused = risk_coverage(fused, y)
    out["aurc"] = {
        "calibrated_prob": round(rc_prob["aurc"], 4),
        "evidence_support": round(rc_support["aurc"], 4),
        "fused": round(rc_fused["aurc"], 4),
        "nli_verifier": round(risk_coverage(nli, y)["aurc"], 4),
    }
    out["risk_coverage_curve"] = {
        "coverage": rc_prob["curve"][0],
        "risk_calibrated_prob": rc_prob["curve"][1],
        "risk_nli_verifier": risk_coverage(nli, y)["curve"][1],
        "risk_support": rc_support["curve"][1],
    }

    # (5) "应暂缓"集合（gold 证据未被保留 / 无证据）：只用于分析，不作为系统输入
    idx = [i for i, s in enumerate(samples) if s["gold_used"] == 0 or s["has_evidence"] == 0]
    out["should_defer"] = {
        "n": len(idx),
        "ids": [samples[i]["sample_id"] for i in idx],
        "always_answer_wrong_rate": float(np.mean([1 - y[i] for i in idx])) if idx else float("nan"),
        "verifier_threshold_wrong_rate": float(
            np.mean([1 - y[i] for i in idx if (out["P1_verifier_threshold"].get("tau", 1.0) <= nli[i])])
        ) if idx else float("nan"),
        "five_level_wrong_rate": float(
            np.mean([1 - y[i] for i in idx if codes[i] in ("CONFIRMED", "SUPPORTED")])
        ) if idx and any(codes[i] in ("CONFIRMED", "SUPPORTED") for i in idx) else float("nan"),
        "five_level_answered": int(sum(codes[i] in ("CONFIRMED", "SUPPORTED") for i in idx)),
        "five_level_not_answered_rate": float(
            np.mean([codes[i] not in ("CONFIRMED", "SUPPORTED") for i in idx])
        ) if idx else float("nan"),
    }
    return out


def main() -> None:
    samples = build_samples()
    e1 = exp1(samples)
    e2 = exp2(samples)
    e3 = exp3(samples, e2["oof_prob_main"])

    with open(os.path.join(OUT, "exp1_path_search.json"), "w", encoding="utf-8") as f:
        json.dump(e1, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "exp2_calibration.json"), "w", encoding="utf-8") as f:
        json.dump({"metrics": e2["metrics"], "reliability_curves": e2["reliability_curves"]},
                  f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "exp3_decision.json"), "w", encoding="utf-8") as f:
        json.dump(e3, f, ensure_ascii=False, indent=1)

    # 逐样本特征（不含 path 明细，便于检查）
    keys = [k for k in samples[0] if k != "paths"]
    with open(os.path.join(OUT, "samples_full.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(keys) + ",calibrated_prob,decision_code,fused_score\n")
        for s, p, c in zip(samples, e2["oof_prob_main"], apply_policy(
            e2["oof_prob_main"],
            [x["support_min"] for x in samples],
            [x["n_claims"] for x in samples],
            [x["has_evidence"] for x in samples],
            DecisionPolicy(),
        )):
            f.write(",".join(str(s[k]) for k in keys) + f",{p:.4f},{c},\n")

    # 证据路径示例（供论文 case study 使用）
    examples = []
    for s in samples[:0]:
        pass
    for s in samples:
        if s["paths"]:
            examples.append({"sample_id": s["sample_id"], "y": s["y"],
                             "support_min": s["support_min"], "paths": s["paths"]})
            if len(examples) >= 20:
                break
    with open(os.path.join(OUT, "path_examples.json"), "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=1)

    # 控制台摘要
    print("== Exp1 证据路径搜索 ==")
    for row in e1["auroc_table"]:
        print(f"  {row['signal']:32s} AUROC={row['auroc']:.4f}")
    print("  cost:", e1["cost"])
    print("== Exp2 置信度校准 ==")
    for k, v in e2["metrics"].items():
        print(f"  {k:26s} ECE={v['ece']:.4f} Brier={v['brier']:.4f} "
              f"logloss={v['log_loss']:.4f} AUROC={v['auroc']:.4f}")
    print("== Exp3 五档决策 ==")
    print("  P0:", e3["P0_no_abstention"])
    print("  P1:", e3["P1_verifier_threshold"])
    print("  P2:", e3["P2_five_level_decision"])
    print("  codes:", e3["code_distribution"])
    print("  AURC:", e3["aurc"])
    print("  should_defer:", e3["should_defer"])


if __name__ == "__main__":
    main()
