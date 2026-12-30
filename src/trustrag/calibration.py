"""模块②：置信度校准（Tukey 幂变换 + Top-K 统计矩迁移 + 单调/logistic 标定）。

动机（来自实测数据）
--------------------
CSC-RAG 模块③ 的 NLI 校验分均值 0.857，而实际答案正确率只有 0.764：
- 过度自信 → ECE 高；
- 判别力弱 → 与正确性的 AUROC 仅 0.55；
- 分数集中在 [0.85, 0.95]，几乎无法区分"证据真撑得住"和"证据其实只覆盖半句"。

本模块借用小样本图像分类中"特征分布校准"的两步做法（Tukey 幂变换 + 基类
统计矩迁移），把它迁移到**置信度分数**上：

1. Tukey 幂变换：找一个 λ 使分数分布的偏度接近 0，把挤在 0.9 附近的分数
   拉开（不改排序，只改刻度）；
2. Top-K 统计矩迁移：用拟合集里"最自信的 Top-K 样本"的 μ_K、σ_K 做标准化，
   把不同信号的量纲拉齐，等价于小样本里"用基类统计矩校准新类"；
3. 在标准化特征上拟合 logistic 标定，输出 p̂ = P(答案正确)。

所有指标均为 5 折交叉拟合的 out-of-fold 结果（不会用测试样本拟合自己）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .metrics import binary_ece, brier


# ----------------------------- Tukey 幂变换 ----------------------------- #
def tukey_transform(x: np.ndarray, lam: float) -> np.ndarray:
    """Tukey 幂变换（x ∈ (0,1]）：λ→0 时退化为 log。"""
    x = np.clip(np.asarray(x, dtype=float), 1e-6, 1.0)
    if abs(lam) < 1e-8:
        return np.log(x)
    return (x ** lam - 1.0) / lam


def skewness(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=float)
    if v.size < 3 or v.std() < 1e-12:
        return 0.0
    m = v - v.mean()
    return float((m ** 3).mean() / (m.std() ** 3))


def fit_tukey_lambda(x: np.ndarray, grid: Optional[Sequence[float]] = None) -> float:
    """在网格上选使变换后偏度绝对值最小的 λ。"""
    grid = grid if grid is not None else np.round(np.arange(-1.0, 2.01, 0.05), 2)
    best_lam, best_skew = 0.0, float("inf")
    for lam in grid:
        z = tukey_transform(x, float(lam))
        if not np.isfinite(z).all():
            continue
        s = abs(skewness(z))
        if s < best_skew:
            best_skew, best_lam = s, float(lam)
    return best_lam


# -------------------------- Top-K 统计矩迁移 --------------------------- #
def topk_moments(z: np.ndarray, k: int) -> Tuple[float, float]:
    z = np.asarray(z, dtype=float)
    k = max(2, min(k, len(z)))
    top = np.sort(z)[-k:]
    return float(top.mean()), float(top.std() + 1e-8)


def moment_transfer(z: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return (np.asarray(z, dtype=float) - mu) / sigma


# ----------------------------- logistic 标定 ---------------------------- #
@dataclass
class LogisticCalibrator:
    w: Optional[np.ndarray] = None
    b: float = 0.0
    l2: float = 1e-2
    iters: int = 400
    lr: float = 0.5

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticCalibrator":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        for _ in range(self.iters):
            p = self._sigmoid(X @ self.w + self.b)
            g_w = X.T @ (p - y) / n + self.l2 * self.w
            g_b = float((p - y).mean())
            self.w -= self.lr * g_w
            self.b -= self.lr * g_b
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._sigmoid(np.asarray(X, dtype=float) @ self.w + self.b)


# ------------------------------- 校准器 -------------------------------- #
@dataclass
class ScoreCalibrator:
    """一条"分数 → 概率"的完整标定链：Tukey 幂变换 → 矩迁移 → logistic。"""

    lam: float = 1.0
    mu: float = 0.0
    sigma: float = 1.0
    col_mean: Optional[np.ndarray] = None
    col_std: Optional[np.ndarray] = None
    model: Optional[LogisticCalibrator] = None
    top_k: int = 12
    first_col: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray, first_col: int = 0) -> "ScoreCalibrator":
        X = np.asarray(X, dtype=float)
        self.first_col = first_col
        self.lam = fit_tukey_lambda(X[:, first_col])
        Z = self._raw_transform(X)
        self.mu, self.sigma = topk_moments(Z[:, first_col], self.top_k)
        self.col_mean = Z.mean(axis=0)
        self.col_std = Z.std(axis=0) + 1e-8
        Z = self._standardise(Z)
        self.model = LogisticCalibrator().fit(Z, y)
        return self

    def _raw_transform(self, X: np.ndarray) -> np.ndarray:
        Z = np.array(X, dtype=float, copy=True)
        Z[:, self.first_col] = tukey_transform(Z[:, self.first_col], self.lam)
        return Z

    def _standardise(self, Z: np.ndarray) -> np.ndarray:
        Z = np.array(Z, dtype=float, copy=True)
        # 主分数：Top-K 统计矩迁移（用拟合集中最自信 Top-K 的 μ/σ 做标准化）
        Z[:, self.first_col] = moment_transfer(Z[:, self.first_col], self.mu, self.sigma)
        # 其余特征：常规 z-score
        mask = np.ones(Z.shape[1], dtype=bool)
        mask[self.first_col] = False
        if mask.any():
            Z[:, mask] = (Z[:, mask] - self.col_mean[mask]) / self.col_std[mask]
        return Z

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = self._standardise(self._raw_transform(np.asarray(X, dtype=float)))
        return self.model.predict(Z)


def cross_fit_proba(X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 42,
                    top_k: int = 12) -> np.ndarray:
    """K 折交叉拟合，返回 out-of-fold 概率（避免用测试样本拟合自己）。"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, n_splits)
    out = np.zeros(n)
    for i in range(n_splits):
        test = folds[i]
        train = np.concatenate([folds[j] for j in range(n_splits) if j != i])
        cal = ScoreCalibrator(top_k=top_k).fit(X[train], y[train])
        out[test] = cal.predict_proba(X[test])
    return out


def calibration_report(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> Dict[str, float]:
    from .metrics import auroc, log_loss

    return {
        "n": int(len(conf)),
        "ece": binary_ece(conf, correct, bins),
        "brier": brier(conf, correct),
        "log_loss": log_loss(conf, correct),
        "auroc": auroc(conf, correct),
        "mean_conf": float(np.mean(conf)),
        "acc": float(np.mean(correct)),
    }
