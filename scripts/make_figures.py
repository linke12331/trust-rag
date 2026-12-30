"""由 experiments/out/*.json 生成论文用图（300 DPI）。"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "out")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10


def load(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return json.load(f)


def fig1():
    e1 = load("exp1_path_search.json")
    rows = e1["auroc_table"]
    names = [r["signal"] for r in rows]
    vals = [r["auroc"] for r in rows]
    order = np.argsort(vals)
    names = [names[i] for i in order]
    vals = [vals[i] for i in order]
    colors = ["#c0392b" if "现状" in n else "#2e86c1" for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.barh(names, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=9)
    ax.axvline(0.5, ls="--", lw=1, color="gray")
    ax.set_xlim(0.4, 0.95)
    ax.set_xlabel("AUROC（预测答案是否正确）")
    ax.set_title("图1  不同证据信号的判别力：NLI 校验分 vs 证据路径支撑度")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_signal_auroc.png"), dpi=300)
    plt.close(fig)


def fig2():
    e2 = load("exp2_calibration.json")
    curves = e2["reliability_curves"]
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], ls="--", color="gray", label="完美校准")
    for name, label in [
        ("B0_v_overall", "现状：NLI 校验分 v_overall"),
        ("M1_calib_nli_primary", "本模块：Tukey+矩迁移+logistic"),
    ]:
        rc = curves[name]
        xs = [p[0] for p in rc]
        ys = [p[1] for p in rc]
        ax.plot(xs, ys, marker="o", label=label)
    m = e2["metrics"]
    txt = (
        f"ECE: {m['B0_v_overall']['ece']:.3f} → {m['M2_calib_support_primary']['ece']:.3f}\n"
        f"Brier: {m['B0_v_overall']['brier']:.3f} → {m['M2_calib_support_primary']['brier']:.3f}\n"
        f"Brier: {m['B0_v_overall']['brier']:.3f} → {m['M1_calib_nli_primary']['brier']:.3f} (M1)"
    )
    ax.text(0.03, 0.78, txt, fontsize=8, va="top")
    ax.set_xlabel("置信度")
    ax.set_ylabel("实际正确率")
    ax.set_title("图2  可靠性曲线（5 折交叉拟合）")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_reliability.png"), dpi=300)
    plt.close(fig)


def fig3():
    e3 = load("exp3_decision.json")
    rc = e3["risk_coverage_curve"]
    cov = rc["coverage"]
    aurc = e3["aurc"]
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for key, label, style, aurc_key in [
        ("risk_nli_verifier", "现状信号：NLI 校验分", "--", "nli_verifier"),
        ("risk_calibrated_prob", "校准概率（p_hat）", "-", "calibrated_prob"),
        ("risk_support", "证据支撑度 support_min", "-.", "evidence_support"),
    ]:
        ax.plot(cov, rc[key], style, label=f"{label}  AURC={aurc[aurc_key]:.3f}")
    ax.set_xlabel("覆盖率（作答比例）")
    ax.set_ylabel("误答率（作答中答错的比例）")
    ax.set_title("图3  风险-覆盖曲线：自动弃权的收益（融合分 AURC=%.3f）" % aurc["fused"])
    ax.legend(fontsize=8)
    ax.invert_xaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_risk_coverage.png"), dpi=300)
    plt.close(fig)


def fig4():
    e3 = load("exp3_decision.json")
    p0 = e3["P0_no_abstention"]
    p1 = e3["P1_verifier_threshold"]
    p2 = e3["P2_five_level_decision"]
    labels = ["P0 系统原样\n(不弃权)", "P1 校验分阈值\n(τ=%.2f)" % p1.get("tau", 0.9), "P2 五档决策\n+显式弃权"]
    cov = [p0["coverage"], p1.get("coverage", 0), p2["coverage"]]
    wr = [p0["wrong_rate_when_answering"], p1.get("wrong_rate_when_answering", 0),
          p2["wrong_rate_when_answering"]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.bar(x - 0.2, cov, 0.4, label="覆盖率", color="#5dade2")
    ax.bar(x + 0.2, wr, 0.4, label="作答时误答率", color="#e59866")
    for i, (c, w) in enumerate(zip(cov, wr)):
        ax.text(i - 0.2, c + 0.01, f"{c:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.2, w + 0.01, f"{w:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_title("图4  三种弃权策略：覆盖率与误答率的权衡")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_policies.png"), dpi=300)
    plt.close(fig)


def fig5():
    import csv

    rows = list(csv.DictReader(open(os.path.join(OUT, "samples_full.csv"), encoding="utf-8")))
    ok = [float(r["support_min"]) for r in rows if r["y"] == "1"]
    bad = [float(r["support_min"]) for r in rows if r["y"] == "0"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    bins = np.linspace(0, 1, 21)
    ax.hist(ok, bins=bins, alpha=0.65, label=f"答案正确 (n={len(ok)})", color="#2e86c1")
    ax.hist(bad, bins=bins, alpha=0.65, label=f"答案错误 (n={len(bad)})", color="#c0392b")
    ax.set_xlabel("最小证据支撑度 min support")
    ax.set_ylabel("样本数")
    ax.set_title("图5  证据支撑度对答案正确性的区分")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_support_hist.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    print("figures written to", FIG)
