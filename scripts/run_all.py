"""新增模块①②③ 的离线评测入口。

只依赖 numpy：不加载编码器/重排器/校验器权重，不调用任何 LLM API。
所有指标都由随包的逐题预测 jsonl 与语料 jsonl 现算，可一键复现。

口径说明（重要）
----------------
骨干 CSC-RAG 的校验器会把"信息不足 / 无法确定"这类**元说明陈述**标记为
`exempt_meta_statement=true`（36 条，涉及 35 个样本），即它们不需要证据支撑。
本文**主口径**沿用该豁免规则：只用"实质陈述"计算证据支撑度（support_min 等），
决策层也只看实质陈述条数；**敏感性口径**（不剔除元说明）一并输出，
放在 json 的 `sensitivity_all_claims` 里，用于说明"若把元说明也算进来，
指标会被'是否在拒答'这一信号抬高"。

用法：
    python scripts/run_all.py            # 跑全部实验并写出 CSV/JSON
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
    rank_normalise,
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


# ---------------------------------------------------------------------- #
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


def _support_block(claims, doc_texts) -> Dict[str, float]:
    a = sample_support(claims, doc_texts, "astar")
    m = sample_support(claims, doc_texts, "mcts")
    a1 = a_1hop(claims, doc_texts)
    return {
        "n_claims": len(claims),
        "n_support_paths": a.n_support_paths,
        "support_min": a.support_min,
        "support_mean": a.support_mean,
        "support_min_1hop": a1.support_min,
        "support_mean_1hop": a1.support_mean,
        "doc_cov_min": doc_level_coverage(claims, doc_texts),
        "support_min_mcts": m.support_min,
        "mean_expansions_astar": a.mean_expansions,
        "mean_expansions_mcts": m.mean_expansions,
        "elapsed_ms_astar": a.elapsed_ms,
        "elapsed_ms_mcts": m.elapsed_ms,
        "mean_hops_astar": a.mean_hops,
        "claims_gaining_by_bridge": sum(
            1 for x, y2 in zip(a1.per_claim, a.per_claim) if y2["support"] > x["support"] + 1e-9
        ),
    }


def build_samples():
    rows = load_jsonl(os.path.join(DATA, "preds_hak_Hani_csc_rag_full_noise30.jsonl"))
    corpus = {d["doc_id"]: d for d in load_jsonl(os.path.join(DATA, "corpus_zh_eval_noise30.jsonl"))}
    samples = []
    for r in rows:
        va = r.get("verifier_after") or {}
        reports = va.get("claim_reports", []) if va else []
        claims_all = [c["claim"] for c in reports]
        claims_sub = [c["claim"] for c in reports if not c.get("exempt_meta_statement", False)]
        used = list(r.get("used_doc_ids", []))
        doc_texts = [(d, corpus.get(d, {}).get("text", "")) for d in used]

        primary = _support_block(claims_sub, doc_texts)      # 主口径：剔除元说明
        sensitivity = _support_block(claims_all, doc_texts)  # 敏感性：含元说明

        rec = {
            "sample_id": r["sample_id"],
            "y": int(r["judge_fact_acc"]),
            "hallucinated": int(r["judge_hallucinated"]),
            "system_abstained": int(bool(r["abstained"])),
            "n_used": len(used),
            "has_evidence": int(len(used) > 0),
            "gold_used": int(r["gold_doc_id_zh"] in used),
            "ans_len": len(r.get("final_answer", "")),
            "v_overall": float(va.get("overall_score", 0.0)) if va else 0.0,
            "v_min": float(va.get("min_claim_score", 0.0)) if va else 0.0,
            "v_mean": float(va.get("mean_claim_score", 0.0)) if va else 0.0,
            "n_claims_total": len(claims_all),
            "n_claims_exempt": len(claims_all) - len(claims_sub),
        }
        for k, v in primary.items():
            rec[k] = v
        for k, v in sensitivity.items():
            rec[k + "_all"] = v
        samples.append(rec)
    return samples


def as_all_claims(samples: List[dict]) -> List[dict]:
    """把敏感性口径的字段改名成主字段，复用同一套 exp2/exp3 流程。"""
    out = []
    for s in samples:
        t = dict(s)
        for k in list(s):
            if k.endswith("_all"):
                t[k[: -len("_all")]] = s[k]
        out.append(t)
    return out


# ---------------------------------------------------------------------- #
def exp1(samples) -> Dict:
    y = np.array([s["y"] for s in samples])
    table = []
    for name, key in [
        ("NLI 校验分 v_min（现状）", "v_min"),
        ("NLI 校验分 v_overall（现状）", "v_overall"),
        ("文档级词面覆盖（扁平，消融）", "doc_cov_min"),
        ("句子级 1-hop 支撑（消融）", "support_min_1hop"),
        ("A* ≤2 跳证据路径（本模块）", "support_min"),
        ("MCTS 证据路径（对照）", "support_min_mcts"),
    ]:
        table.append({"signal": name, "key": key,
                      "auroc": round(auroc([s[key] for s in samples], y), 4)})
    # 敏感性口径（含元说明陈述）
    for name, key in [
        ("〔敏感性〕A* 路径，含元说明陈述", "support_min_all"),
        ("〔敏感性〕文档级覆盖，含元说明陈述", "doc_cov_min_all"),
    ]:
        table.append({"signal": name, "key": key,
                      "auroc": round(auroc([s[key] for s in samples], y), 4)})

    claims_total = int(sum(s["n_claims"] for s in samples))
    claims_with_path = int(sum(s["n_support_paths"] for s in samples))
    claims_total_all = int(sum(s["n_claims_all"] for s in samples))
    claims_with_path_all = int(sum(s["n_support_paths_all"] for s in samples))
    cost = {
        "astar_mean_expansions": round(float(np.mean([s["mean_expansions_astar"] for s in samples])), 2),
        "mcts_mean_expansions": round(float(np.mean([s["mean_expansions_mcts"] for s in samples])), 2),
        "astar_mean_ms_per_sample": round(float(np.mean([s["elapsed_ms_astar"] for s in samples])), 3),
        "astar_ms_per_claim": round(
            float(np.sum([s["elapsed_ms_astar"] for s in samples]) / max(1, claims_total)), 3),
        "mcts_mean_ms_per_sample": round(float(np.mean([s["elapsed_ms_mcts"] for s in samples])), 3),
        "astar_mean_hops": round(float(np.mean([s["mean_hops_astar"] for s in samples])), 3),
        "sample_path_rate": round(float(np.mean([s["n_support_paths"] > 0 for s in samples])), 4),
        "samples_with_path": int(sum(1 for s in samples if s["n_support_paths"] > 0)),
        "statement_path_rate": round(claims_with_path / max(1, claims_total), 4),
        "statements_total": claims_total,
        "statements_with_path": claims_with_path,
        "claims_exempt_total": int(sum(s["n_claims_exempt"] for s in samples)),
        "samples_with_exempt": int(sum(1 for s in samples if s["n_claims_exempt"] > 0)),
        "mean_support_min_1hop": round(float(np.mean([s["support_min_1hop"] for s in samples])), 4),
        "mean_support_min_astar": round(float(np.mean([s["support_min"] for s in samples])), 4),
        "claims_gaining_by_bridge": int(sum(s["claims_gaining_by_bridge"] for s in samples)),
        "〔敏感性〕statement_path_rate": round(claims_with_path_all / max(1, claims_total_all), 4),
        "〔敏感性〕statements_total": claims_total_all,
        "〔敏感性〕statements_with_path": claims_with_path_all,
    }
    return {"auroc_table": table, "cost": cost}


# ---------------------------------------------------------------------- #
def exp2(samples) -> Dict:
    """置信度校准：5 折交叉拟合的 out-of-fold 结果。"""
    y = np.array([s["y"] for s in samples], dtype=float)
    X_full = np.array(
        [[s["v_overall"], s["support_min"], s["n_claims"], s["ans_len"], s["has_evidence"]]
         for s in samples], dtype=float)
    X_support = np.array(
        [[s["support_min"], s["v_min"], s["n_claims"], s["ans_len"], s["has_evidence"]]
         for s in samples], dtype=float)

    results = {}
    for name, key in [("B0_v_overall", "v_overall"), ("B1_v_min", "v_min")]:
        results[name] = calibration_report(np.array([s[key] for s in samples], dtype=float), y)

    # B2：仅 Tukey 幂变换（λ 用交叉拟合）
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
    results["B3_support_only"] = calibration_report(X_support[:, 0], y)

    p_main = cross_fit_proba(X_full, y, n_splits=5, seed=42)     # M1
    p_sup = cross_fit_proba(X_support, y, n_splits=5, seed=42)   # M2
    results["M1_calib_nli_primary"] = calibration_report(p_main, y)
    results["M2_calib_support_primary"] = calibration_report(p_sup, y)

    # 多随机划分的稳定性：ECE 在 n=246、10 箱下方差较大，这里给出 20 次重复的均值 ± 标准差
    seed_stats = {}
    for name, X in (("M1", X_full), ("M2", X_support)):
        eces, briers, lls, aucs = [], [], [], []
        for seed in range(20):
            p_oof = cross_fit_proba(X, y, n_splits=5, seed=seed)
            rep = calibration_report(p_oof, y)
            eces.append(rep["ece"]); briers.append(rep["brier"])
            lls.append(rep["log_loss"]); aucs.append(rep["auroc"])
        seed_stats[name] = {
            "n_seeds": 20,
            "ece_mean": round(float(np.mean(eces)), 4), "ece_std": round(float(np.std(eces)), 4),
            "brier_mean": round(float(np.mean(briers)), 4), "brier_std": round(float(np.std(briers)), 4),
            "log_loss_mean": round(float(np.mean(lls)), 4), "log_loss_std": round(float(np.std(lls)), 4),
            "auroc_mean": round(float(np.mean(aucs)), 4), "auroc_std": round(float(np.std(aucs)), 4),
        }
    for name, key in (("B0", "v_overall"), ("B1", "v_min"), ("B3", "support_min")):
        conf = np.array([s[key] for s in samples], dtype=float)
        rep = calibration_report(conf, y)
        seed_stats[name] = {"ece_mean": round(rep["ece"], 4), "ece_std": 0.0,
                            "brier_mean": round(rep["brier"], 4), "brier_std": 0.0,
                            "log_loss_mean": round(rep["log_loss"], 4), "log_loss_std": 0.0,
                            "auroc_mean": round(rep["auroc"], 4), "auroc_std": 0.0,
                            "note": "无需拟合，值为定值"}

    curves = {}
    edges = np.linspace(0, 1, 11)
    for name, conf in [
        ("B0_v_overall", np.array([s["v_overall"] for s in samples])),
        ("M1_calib_nli_primary", p_main),
        ("M2_calib_support_primary", p_sup),
    ]:
        rc = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
            if m.any():
                rc.append([float(conf[m].mean()), float(y[m].mean()), int(m.sum())])
        curves[name] = rc

    return {"metrics": results, "reliability_curves": curves, "seed_stability": seed_stats,
            "oof_prob": p_sup.tolist(), "oof_prob_main": p_main.tolist()}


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

    answered_sys = np.array([s["system_abstained"] == 0 for s in samples])
    out["P0_no_abstention"] = {
        "coverage": float(answered_sys.mean()),
        "answer_accuracy": float(y[answered_sys].mean()),
        "wrong_rate_when_answering": float(1 - y[answered_sys].mean()),
        "system_abstained": int(sum(s["system_abstained"] for s in samples)),
        "answered": int(answered_sys.sum()),
        "wrong_answered": int((1 - y[answered_sys]).sum()),
        "net_value": int(int(y[answered_sys].sum())
                          - policy.cost_false * int((1 - y[answered_sys]).sum())),
    }

    # verifier 阈值弃权（把 NLI 分数当置信度；τ 在**测试集**上按准确率扫描选取，
    # 这一做法对基线有利，论文中已注明）
    best = None
    for tau in np.round(np.arange(0.3, 1.0, 0.05), 2):
        answered = nli >= tau
        if answered.sum() == 0:
            continue
        rec = {"tau": float(tau), "coverage": float(answered.mean()),
               "wrong_rate_when_answering": float(1 - y[answered].mean()),
               "answer_accuracy": float(y[answered].mean()),
               "answered": int(answered.sum()),
               "wrong_answered": int((1 - y[answered]).sum()),
               "tau_selected_on": "test-set accuracy scan (favours baseline)"}
        if best is None or rec["answer_accuracy"] > best["answer_accuracy"]:
            best = rec
    out["P1_verifier_threshold"] = best or {}

    dv = decision_value(codes, y, policy)
    out["P2_five_level_decision"] = dv
    out["code_distribution"] = {c: codes.count(c) for c in sorted(set(codes))}

    # 风险-覆盖：逐路信号 + 融合消融（三路信号并不独立，故报告三种组合）
    rc_prob = risk_coverage(prob, y)
    rc_support = risk_coverage(support, y)
    rc_fused = risk_coverage(fused, y)
    two_way = 0.50 * rank_normalise(support) + 0.30 * rank_normalise(prob)
    rc_two = risk_coverage(two_way, y)
    rc_nli = risk_coverage(nli, y)
    out["aurc"] = {
        "nli_verifier": round(rc_nli["aurc"], 4),
        "calibrated_prob": round(rc_prob["aurc"], 4),
        "evidence_support": round(rc_support["aurc"], 4),
        "fuse_support_prob": round(rc_two["aurc"], 4),
        "fused": round(rc_fused["aurc"], 4),
    }
    out["risk_coverage_curve"] = {
        "coverage": rc_prob["curve"][0],
        "risk_calibrated_prob": rc_prob["curve"][1],
        "risk_nli_verifier": rc_nli["curve"][1],
        "risk_support": rc_support["curve"][1],
    }

    # "应暂缓"分析集（gold 证据未被保留 / 无证据）：只用于分析，不作为系统输入
    idx = [i for i, s in enumerate(samples) if s["gold_used"] == 0 or s["has_evidence"] == 0]
    answered_idx = [i for i in idx if codes[i] in ("CONFIRMED", "SUPPORTED")]
    out["should_defer"] = {
        "n": len(idx),
        "ids": [samples[i]["sample_id"] for i in idx],
        "system_answered": int(sum(samples[i]["system_abstained"] == 0 for i in idx)),
        "system_wrong_when_answered": int(sum((1 - y[i]) for i in idx
                                             if samples[i]["system_abstained"] == 0)),
        "five_level_answered": len(answered_idx),
        "five_level_wrong_when_answered": int(sum(1 - y[i] for i in answered_idx)),
        "note": "四例的 gold 证据都未被保留；系统原样答了 1 例（错），五档决策 4/4 全部未作答（误答率分母为 0）",
    }
    return out


def main() -> None:
    samples = build_samples()
    e1 = exp1(samples)
    e2 = exp2(samples)
    e3 = exp3(samples, e2["oof_prob_main"])

    # 敏感性口径（含元说明陈述）：同一套流程重跑一遍
    samples_all = as_all_claims(samples)
    e2_all = exp2(samples_all)
    e3_all = exp3(samples_all, e2_all["oof_prob_main"])

    with open(os.path.join(OUT, "exp1_path_search.json"), "w", encoding="utf-8") as f:
        json.dump(e1, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "exp2_calibration.json"), "w", encoding="utf-8") as f:
        json.dump({"metrics": e2["metrics"], "reliability_curves": e2["reliability_curves"],
                   "seed_stability": e2["seed_stability"]},
                  f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "exp3_decision.json"), "w", encoding="utf-8") as f:
        json.dump(e3, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "sensitivity_all_claims.json"), "w", encoding="utf-8") as f:
        json.dump({"exp2": e2_all["metrics"], "exp3": e3_all}, f, ensure_ascii=False, indent=1)

    keys = [k for k in samples[0]]
    codes = apply_policy(
        e2["oof_prob_main"], [x["support_min"] for x in samples],
        [x["n_claims"] for x in samples], [x["has_evidence"] for x in samples], DecisionPolicy())
    with open(os.path.join(OUT, "samples_full.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(keys) + ",calibrated_prob,decision_code\n")
        for s, p, c in zip(samples, e2["oof_prob_main"], codes):
            f.write(",".join(str(s[k]) for k in keys) + f",{p:.4f},{c}\n")

    examples = []
    for s in samples:
        if s["n_support_paths"] > 0:
            examples.append({"sample_id": s["sample_id"], "y": s["y"],
                             "support_min": s["support_min"]})
            if len(examples) >= 20:
                break
    with open(os.path.join(OUT, "path_examples.json"), "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=1)

    print("== Exp1 证据路径搜索（主口径：剔除元说明陈述）==")
    for row in e1["auroc_table"]:
        print(f"  {row['signal']:34s} AUROC={row['auroc']:.4f}")
    print("  cost:", json.dumps(e1["cost"], ensure_ascii=False))
    print("== Exp2 置信度校准 ==")
    for k, v in e2["metrics"].items():
        print(f"  {k:26s} ECE={v['ece']:.4f} Brier={v['brier']:.4f} "
              f"logloss={v['log_loss']:.4f} AUROC={v['auroc']:.4f}")
    print("== Exp3 五档决策 ==")
    print("  P0:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e3["P0_no_abstention"].items()})
    print("  P1:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e3["P1_verifier_threshold"].items()})
    print("  P2:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e3["P2_five_level_decision"].items()})
    print("  codes:", e3["code_distribution"])
    print("  AURC:", e3["aurc"])
    print("  should_defer:", e3["should_defer"])
    print("== 敏感性（含元说明陈述）==")
    print("  M1 ECE/Brier:", round(e2_all["metrics"]["M1_calib_nli_primary"]["ece"], 4),
          round(e2_all["metrics"]["M1_calib_nli_primary"]["brier"], 4))
    print("  P2:", {k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in e3_all["P2_five_level_decision"].items()})
    print("  AURC:", e3_all["aurc"])


if __name__ == "__main__":
    main()
