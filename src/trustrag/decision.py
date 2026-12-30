"""模块③：秩融合 + 五档决策码 + 显式弃权。

把报告 B（电脑故障诊断混合推理）里的"定域—定序—定策"三层搬到低资源 RAG：

    定域  ：证据路径是否存在（模块① 找到了支撑句，才进入候选）；
    定序  ：三路信号做**秩融合**（量纲不同，不可直接相加，只比排序）：
            0.50·rank(证据支撑 support_min)   —— 对应规则的 CF（可追溯证据）
            0.30·rank(校准概率 p̂)             —— 对应贝叶斯后验
            0.20·rank(NLI 校验分 v_min)        —— 对应 D-S 的 BetP
    定策  ：输出五档决策码，并在证据不足时**显式弃权**，而不是硬答。

五档决策码：
    CONFIRMED        证据支撑强 + 校准置信高：可直接作答
    SUPPORTED        支撑与置信均在阈值之上，但未达 CONFIRMED
    UNCERTAIN_ONLY   有证据但支撑弱，只有不确定性信号在支撑
    CONFLICTING      多条原子陈述，最小支撑极低（陈述之间不自洽）
    FORCED_ANSWER    没有任何证据仍被迫作答（系统无法弃权）
    ABSTAIN          显式拒答：证据不足/自相矛盾，宁可不说
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

WEIGHTS = {"support": 0.50, "prob": 0.30, "nli": 0.20}

CODE_ORDER = ["CONFIRMED", "SUPPORTED", "UNCERTAIN_ONLY", "CONFLICTING", "FORCED_ANSWER", "ABSTAIN"]


def rank_normalise(x: Sequence[float]) -> np.ndarray:
    """把一路信号转成 [0,1] 的分位秩（越大越好），消除量纲差异。"""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return x
    order = np.argsort(np.argsort(np.nan_to_num(x, nan=-1e9)))
    return order / max(1, n - 1)


def fused_score(support: Sequence[float], prob: Sequence[float], nli: Sequence[float]) -> np.ndarray:
    return (
        WEIGHTS["support"] * rank_normalise(support)
        + WEIGHTS["prob"] * rank_normalise(prob)
        + WEIGHTS["nli"] * rank_normalise(np.nan_to_num(np.asarray(nli, dtype=float), nan=0.0))
    )


@dataclass
class DecisionPolicy:
    tau_prob: float = 0.55        # 校准概率阈值
    tau_support: float = 0.25     # 证据支撑阈值
    tau_support_confirm: float = 0.50
    tau_prob_confirm: float = 0.70
    cost_false: float = 2.0       # 一次误答的代价（相对一次答对 = 1）

    def code(self, p: float, support: float, n_claims: int, has_evidence: bool) -> str:
        if not has_evidence:
            return "ABSTAIN"
        if n_claims >= 2 and support < self.tau_support:
            return "CONFLICTING"
        if support < self.tau_support:
            return "UNCERTAIN_ONLY"
        if p >= self.tau_prob_confirm and support >= self.tau_support_confirm:
            return "CONFIRMED"
        if p >= self.tau_prob:
            return "SUPPORTED"
        return "ABSTAIN"

    def answer(self, code: str) -> bool:
        return code in ("CONFIRMED", "SUPPORTED")


def apply_policy(
    prob: Sequence[float],
    support: Sequence[float],
    n_claims: Sequence[int],
    has_evidence: Sequence[bool],
    policy: DecisionPolicy,
) -> List[str]:
    return [
        policy.code(float(p), float(s), int(n), bool(e))
        for p, s, n, e in zip(prob, support, n_claims, has_evidence)
    ]


def decision_value(codes: Sequence[str], correct: Sequence[int], policy: DecisionPolicy) -> Dict[str, float]:
    """选择性预测的收益核算：答对 +1，答错 −cost_false，弃权 0。"""
    answered = 0
    right = 0
    wrong = 0
    for code, y in zip(codes, correct):
        if code in ("CONFIRMED", "SUPPORTED"):
            answered += 1
            right += int(y == 1)
            wrong += int(y == 0)
    n = len(codes)
    return {
        "n": n,
        "coverage": answered / n if n else 0.0,
        "answer_accuracy": right / answered if answered else float("nan"),
        "wrong_rate_when_answering": wrong / answered if answered else float("nan"),
        "net_value": right - policy.cost_false * wrong,
        "net_value_per_sample": (right - policy.cost_false * wrong) / n if n else 0.0,
    }
