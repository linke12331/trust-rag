"""负结果复现脚本：文档级相似度图的连通性 + BM25 单跳检索召回。

论文 5.1② 用来说明"多跳证据路径为什么一开始建在文档级图上不成立"：
  · 文档级图（节点=文档，边=稀疏 bigram 余弦 ≥ 0.06，每点保留前 6 个邻居）在
    0%/30%/50% 三档噪声库上的平均度数；
  · 同库上 BM25 单跳检索的 R@1 / R@3（对 246 题测试集）。
这两个数字原来只在作者本地算过，这里补成可复现脚本。

用法：python scripts/run_neg_result.py
输出：experiments/out/neg_result_doc_graph.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from trustrag.metrics import recall_at_k  # noqa: E402
from trustrag.text import BM25, normalised_scores, tokenize  # noqa: E402

DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "experiments", "out")

MAX_NEIGHBOURS = 6
MIN_EDGE_WEIGHT = 0.06
RARE_DF_LIMIT = 40


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def doc_graph(texts):
    """稀疏词项重合为边的文档图，返回平均度数。"""
    bm = BM25(texts)
    df = bm.doc_freq
    sets = [set(t) for t in bm.tokens]
    rare = [{t for t in s if df[t] <= RARE_DF_LIMIT} for s in sets]
    postings = {}
    for i, s in enumerate(rare):
        for t in s:
            postings.setdefault(t, []).append(i)
    shared = Counter()
    for t, ids in postings.items():
        if len(ids) > RARE_DF_LIMIT:
            continue
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                shared[(min(ids[a], ids[b]), max(ids[a], ids[b]))] += 1
    adj = {i: [] for i in range(len(texts))}
    for (i, j), c in shared.items():
        w = c / math.sqrt(len(sets[i]) * len(sets[j]) or 1)
        if w < MIN_EDGE_WEIGHT:
            continue
        adj[i].append(w)
        adj[j].append(w)
    degree = sum(min(len(v), MAX_NEIGHBOURS) for v in adj.values()) / len(texts)
    return round(degree, 3), len(shared)


def main() -> None:
    qa = load("qa_hak_Hani_test.jsonl")
    out = {}
    for tag in ("00", "30", "50"):
        docs = load(f"corpus_zh_eval_noise{tag}.jsonl")
        texts = [d["text"] for d in docs]
        ids = [d["doc_id"] for d in docs]
        deg, pairs = doc_graph(texts)
        bm = BM25(texts)
        r1 = r3 = 0.0
        for q in qa:
            rel = normalised_scores(bm.scores(q["question_zh"]))
            order = sorted(range(len(texts)), key=lambda i: -rel[i])[:3]
            ranked = [ids[i] for i in order]
            r1 += recall_at_k(ranked, q["gold_doc_id_zh"], 1)
            r3 += recall_at_k(ranked, q["gold_doc_id_zh"], 3)
        out[f"noise{tag}"] = {
            "docs": len(docs),
            "graph_avg_degree": deg,
            "graph_candidate_pairs": pairs,
            "bm25_recall@1": round(r1 / len(qa), 4),
            "bm25_recall@3": round(r3 / len(qa), 4),
        }
    with open(os.path.join(OUT, "neg_result_doc_graph.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
