"""评测指标：检索指标、校准指标、选择性预测（风险-覆盖）指标。"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


# ----------------------------- 检索指标 ------------------------------- #
def recall_at_k(ranked: Sequence[str], gold: str, k: int) -> float:
    return 1.0 if gold in list(ranked)[:k] else 0.0


def mrr(ranked: Sequence[str], gold: str) -> float:
    for i, d in enumerate(ranked, 1):
        if d == gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], gold: str, k: int) -> float:
    for i, d in enumerate(list(ranked)[:k], 1):
        if d == gold:
            return 1.0 / np.log2(i + 1)
    return 0.0


# ----------------------------- 校准指标 ------------------------------- #
def binary_ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """期望校准误差（等宽分箱）。"""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if len(conf) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if not m.any():
            continue
        ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def brier(conf: np.ndarray, correct: np.ndarray) -> float:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    return float(np.mean((conf - correct) ** 2))


def reliability_curve(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> List[Tuple[float, float, int]]:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if not m.any():
            continue
        out.append((float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return out


# ------------------------ 选择性预测（风险-覆盖） ----------------------- #
def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> Dict[str, float]:
    """自动弃权：按置信度从高到低作答，扫描覆盖阈值。

    返回 AURC（风险-覆盖曲线下面积，越小越好）与若干工作点。
    """
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    order = np.argsort(-conf)
    c, y = conf[order], correct[order]
    n = len(c)
    risks, coverages = [], []
    for i in range(1, n + 1):
        coverages.append(i / n)
        risks.append(1.0 - y[:i].mean())
    cov = np.asarray(coverages)
    risk = np.asarray(risks)
    aurc = float(np.trapezoid(risk, cov)) if hasattr(np, "trapezoid") else float(np.trapz(risk, cov))

    def at_coverage(target: float) -> Tuple[float, float]:
        i = int(np.searchsorted(cov, target - 1e-12))
        i = min(i, n - 1)
        return float(cov[i]), float(risk[i])

    ops = {f"cov{t}": at_coverage(t) for t in (0.5, 0.7, 0.8, 0.9, 1.0)}
    return {"aurc": aurc, "ops": ops, "curve": (cov.tolist(), risk.tolist())}


# ----------------------------- AUROC ----------------------------- #
def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """ROC 曲线下面积（Mann-Whitney U，处理并列值）。"""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    m = ~np.isnan(s)
    s, y = s[m], y[m]
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    # 并列秩平均
    sv = s[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    r_pos = ranks[y == 1].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def log_loss(conf: Sequence[float], correct: Sequence[int]) -> float:
    c = np.clip(np.asarray(conf, dtype=float), 1e-12, 1 - 1e-12)
    y = np.asarray(correct, dtype=float)
    return float(-(y * np.log(c) + (1 - y) * np.log(1 - c)).mean())
