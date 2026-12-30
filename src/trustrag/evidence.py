"""模块①：陈述级证据路径搜索（A* / MCTS）。

问题背景
--------
CSC-RAG 已经把"该看哪篇文档"做到近乎饱和（编码器检索 R@3 = 0.984），
但**答案对不对**仍未被度量：模块③ 的神经 NLI 校验分与答案正确性的
相关性极低（AUROC ≈ 0.55）。瓶颈已从"检索"转移到"证据是否真的支撑了
这句话"。

本模块把"证据支撑"建模成一次**路径搜索**问题：

    原子陈述 c ──支撑边──▶ 证据句 s₁ ──桥接边──▶ 证据句 s₂ ──▶ 文档 d

- 节点：答案切分出的原子陈述、证据文档内的句子、证据文档；
- 支撑边 s(c, s)：陈述词项被该句覆盖的比例（0~1）；
- 桥接边：同一文档内相邻句（跳数以 0.5 的代价惩罚），用于解释"一句话
  由上下文两段拼起来的支撑"；
- 目标：在跳数 ≤ 2 的约束下，找使 覆盖度 − 跳数惩罚 最大化的支撑路径。

A* 与 MCTS 是同一目标函数下的两种搜索策略：
- A*（最佳优先 + 可采纳启发式）确定性、扩展少；
- MCTS（UCT + 随机 rollout）用采样估计支撑强度，作为对照。

模块不依赖 GPU、不加载任何预训练权重：只做词项覆盖与图搜索。
"""
from __future__ import annotations

import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .text import tokenize

SENT_SPLIT = re.compile(r"[。！？；\n\r]+")
HOP_PENALTY = 0.10
MAX_HOPS = 2


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in SENT_SPLIT.split(text or "") if s.strip()]


@dataclass
class SentenceNode:
    index: int
    text: str
    doc_id: str
    tokens: frozenset


@dataclass
class PathResult:
    support: float                 # 支撑强度（并集覆盖度 − 跳数惩罚），越小越可疑
    path: List[int]                # 支撑路径（句子下标），空表示无支撑
    hops: int
    expansions: int
    elapsed_ms: float


@dataclass
class ClaimGraph:
    """单条样本的证据图：节点 = 证据句，边 = 同文档相邻句（桥接）。"""

    sentences: List[SentenceNode]
    claim_tokens: List[frozenset]
    bridges: Dict[int, List[int]] = field(default_factory=dict)

    @classmethod
    def build(cls, claims: Sequence[str], doc_texts: Sequence[Tuple[str, str]]) -> "ClaimGraph":
        nodes: List[SentenceNode] = []
        bridges: Dict[int, List[int]] = {}
        cursor = 0
        for doc_id, text in doc_texts:
            sents = split_sentences(text)
            ids = []
            for s in sents:
                nodes.append(SentenceNode(len(nodes), s, doc_id, frozenset(tokenize(s))))
                ids.append(len(nodes) - 1)
            for a, b in zip(ids, ids[1:]):
                bridges.setdefault(a, []).append(b)
                bridges.setdefault(b, []).append(a)
            cursor += len(ids)
        return cls(
            sentences=nodes,
            claim_tokens=[frozenset(tokenize(c)) for c in claims],
            bridges=bridges,
        )

    # ------------------------------------------------------------------ #
    def covered(self, claim_idx: int, sent_ids: Sequence[int]) -> float:
        ct = self.claim_tokens[claim_idx]
        if not ct:
            return 0.0
        union = set()
        for i in sent_ids:
            union |= self.sentences[i].tokens
        return len(ct & union) / len(ct)

    def direct_support(self, claim_idx: int) -> List[Tuple[float, int]]:
        ct = self.claim_tokens[claim_idx]
        if not ct:
            return []
        out = []
        for n in self.sentences:
            ov = len(ct & n.tokens) / len(ct)
            if ov > 0:
                out.append((ov, n.index))
        out.sort(key=lambda x: x[0], reverse=True)
        return out


# ---------------------------------------------------------------------- #
# A*：状态 = 已选句子集合（≤ MAX_HOPS+1 句）；g = 1 − 覆盖度 + 跳数惩罚；
#     h = max(0, 1 − 覆盖度 − 可获得的额外覆盖度上界) —— 可采纳启发式
# ---------------------------------------------------------------------- #
def astar_support(graph: ClaimGraph, claim_idx: int, max_hops: int = MAX_HOPS,
                  hop_penalty: float = HOP_PENALTY) -> PathResult:
    t0 = time.perf_counter()
    direct = graph.direct_support(claim_idx)
    if not direct:
        return PathResult(0.0, [], 0, 0, (time.perf_counter() - t0) * 1000)

    # 候选起始句：直接支撑度 > 0 的句子（最多取 12 个，按覆盖度）
    start_sents = [i for _, i in direct[:12]]
    best_gain: Dict[int, float] = {i: ov for ov, i in direct[:12]}

    def cost(path: Sequence[int]) -> float:
        return (1.0 - graph.covered(claim_idx, path)) + hop_penalty * (len(path) - 1)

    frontier: List[Tuple[float, float, Tuple[int, ...]]] = []
    for s in start_sents:
        g = cost((s,))
        h = max(0.0, 1.0 - graph.covered(claim_idx, (s,)) - max(0.0, best_gain.get(s, 0.0)))
        frontier.append((g + h, g, (s,)))

    best_path: Tuple[int, ...] = ()
    best_g = float("inf")
    expansions = 0
    closed = set()
    while frontier and expansions < 120:
        frontier.sort(key=lambda x: x[0])
        f, g, path = frontier.pop(0)
        if path in closed:
            continue
        closed.add(path)
        expansions += 1
        if g < best_g:
            best_g, best_path = g, path
        if len(path) - 1 >= max_hops:
            continue
        # 扩展：桥接到相邻句，或补充一个同文档的高覆盖句
        nxt_candidates = set()
        for s in path:
            nxt_candidates.update(graph.bridges.get(s, []))
        for nxt in list(nxt_candidates)[:8]:
            if nxt in path:
                continue
            new_path = path + (nxt,)
            ng = cost(new_path)
            h = max(0.0, 1.0 - graph.covered(claim_idx, new_path))
            frontier.append((ng + h, ng, new_path))

    support = graph.covered(claim_idx, best_path) - hop_penalty * (len(best_path) - 1)
    return PathResult(
        support=max(0.0, support),
        path=list(best_path),
        hops=max(0, len(best_path) - 1),
        expansions=expansions,
        elapsed_ms=(time.perf_counter() - t0) * 1000,
    )


# ---------------------------------------------------------------------- #
# MCTS（UCT）：同一目标函数下的采样式搜索，作为 A* 的对照
# ---------------------------------------------------------------------- #
def mcts_support(graph: ClaimGraph, claim_idx: int, max_hops: int = MAX_HOPS,
                 playouts: int = 60, hop_penalty: float = HOP_PENALTY,
                 c_uct: float = 0.7, rng: Optional[random.Random] = None) -> PathResult:
    """UCT 树搜索：节点 = 已选句子元组，动作 = 追加一句桥接句 / 停止。"""
    t0 = time.perf_counter()
    direct = graph.direct_support(claim_idx)
    if not direct:
        return PathResult(0.0, [], 0, 0, (time.perf_counter() - t0) * 1000)
    rng = rng or random.Random(7)

    def reward(path: Tuple[int, ...]) -> float:
        if not path:
            return 0.0
        return graph.covered(claim_idx, path) - hop_penalty * (len(path) - 1)

    def children(path: Tuple[int, ...]) -> List[Tuple[int, ...]]:
        out: List[Tuple[int, ...]] = []
        if len(path) - 1 >= max_hops:
            return out
        cand = []
        for s in path:
            cand.extend(graph.bridges.get(s, []))
        for c in dict.fromkeys(cand):
            if c not in path:
                out.append(path + (c,))
        return out[:6]

    root: Tuple[int, ...] = ()
    # 根的子节点：直接支撑度最高的若干句
    root_children = [(i,) for _, i in direct[:6]]
    visits: Dict[Tuple[int, ...], int] = {root: 0}
    values: Dict[Tuple[int, ...], float] = {root: 0.0}
    tree: Dict[Tuple[int, ...], List[Tuple[int, ...]]] = {root: root_children}
    for ch in root_children:
        tree.setdefault(ch, children(ch))
    expansions = 0

    for _ in range(playouts):
        path: Tuple[int, ...] = root
        trail = [path]
        while True:
            kids = tree.get(path, [])
            if not kids:
                break
            expansions += 1
            best, best_ucb = None, -1e9
            pn = visits.get(path, 0)
            for k in kids:
                kn = visits.get(k, 0)
                if kn == 0:
                    best = k
                    break
                ucb = values[k] / kn + c_uct * math.sqrt(math.log(pn + 1) / kn)
                if ucb > best_ucb:
                    best_ucb, best = ucb, k
            path = best
            trail.append(path)
            if path not in tree:
                tree[path] = children(path)
        r = reward(path)
        for node in trail:
            visits[node] = visits.get(node, 0) + 1
            values[node] = values.get(node, 0.0) + r

    # 全树中取访问次数≥1 且奖励最大的路径
    best_path: Tuple[int, ...] = ()
    best_value = -1e9
    for node, n in visits.items():
        if node == root or n == 0:
            continue
        v = reward(node)
        if v > best_value + 1e-12 or (abs(v - best_value) < 1e-12 and len(node) < len(best_path)):
            best_value, best_path = v, node
    return PathResult(
        support=max(0.0, best_value if best_value > -1e9 else 0.0),
        path=list(best_path),
        hops=max(0, len(best_path) - 1),
        expansions=expansions,
        elapsed_ms=(time.perf_counter() - t0) * 1000,
    )


# ---------------------------------------------------------------------- #
@dataclass
class SampleSupport:
    support_mean: float
    support_min: float
    n_claims: int
    n_support_paths: int
    mean_hops: float
    mean_expansions: float
    elapsed_ms: float
    per_claim: List[dict]


def sample_support(
    claims: Sequence[str],
    doc_texts: Sequence[Tuple[str, str]],
    searcher: str = "astar",
    hop_penalty: float = HOP_PENALTY,
    max_hops: int = MAX_HOPS,
) -> SampleSupport:
    """对一条样本的所有原子陈述做证据路径搜索，汇总为样本级支撑特征。"""
    graph = ClaimGraph.build(claims, doc_texts)
    results: List[PathResult] = []
    t0 = time.perf_counter()
    for i in range(len(claims)):
        if searcher == "astar":
            results.append(astar_support(graph, i, max_hops=max_hops, hop_penalty=hop_penalty))
        else:
            results.append(mcts_support(graph, i, max_hops=max_hops, hop_penalty=hop_penalty))
    total_ms = (time.perf_counter() - t0) * 1000
    if not results:
        return SampleSupport(0.0, 0.0, 0, 0, 0.0, 0.0, total_ms, [])
    per_claim = [
        {
            "claim": claims[i],
            "support": r.support,
            "hops": r.hops,
            "path_text": [graph.sentences[j].text for j in r.path],
            "path_docs": [graph.sentences[j].doc_id for j in r.path],
        }
        for i, r in enumerate(results)
    ]
    return SampleSupport(
        support_mean=sum(r.support for r in results) / len(results),
        support_min=min(r.support for r in results),
        n_claims=len(claims),
        n_support_paths=sum(1 for r in results if r.path),
        mean_hops=sum(r.hops for r in results) / len(results),
        mean_expansions=sum(r.expansions for r in results) / len(results),
        elapsed_ms=total_ms,
        per_claim=per_claim,
    )
