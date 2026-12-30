"""轻量文本表示：字符 bigram 分词 + BM25。

离线包不含编码器权重，因此模块①（证据路径搜索）使用纯词法的 BM25 作为
"语义距离"的轻量替身；查询使用 qa 数据中的 question_zh（即双言编码器
对齐后的普通话问题文本）。该替换在 README 与论文第 4 章中明确声明。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence

_ASCII = re.compile(r"[a-z0-9]+")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def tokenize(text: str) -> List[str]:
    """字符 bigram + 连续数字/英文串，去除标点与空白。"""
    if not text:
        return []
    text = text.lower()
    chars = _CJK.findall(text)
    grams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    if len(chars) == 1:
        grams = [chars[0]]
    return grams + _ASCII.findall(text)


class BM25:
    """经典 BM25（Okapi），k1/b 采用文献常用默认值。"""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.tokens: List[List[str]] = [tokenize(d) for d in docs]
        self.tfs: List[Counter] = [Counter(t) for t in self.tokens]
        self.lens: List[int] = [len(t) for t in self.tokens]
        self.n_docs = len(docs)
        self.avgdl = sum(self.lens) / max(1, self.n_docs)
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        self.idf: Dict[str, float] = {
            t: math.log(1 + (self.n_docs - c + 0.5) / (c + 0.5)) for t, c in df.items()
        }
        self.doc_freq: Counter = df

    def scores(self, query: str) -> List[float]:
        q_tokens = tokenize(query)
        out = []
        for tf, dl in zip(self.tfs, self.lens):
            s = 0.0
            for t in q_tokens:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                idf = self.idf.get(t, 0.0)
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out

    def rank(self, query: str, top_k: int = 10) -> List[int]:
        sc = self.scores(query)
        order = sorted(range(self.n_docs), key=lambda i: sc[i], reverse=True)
        return order[:top_k]


def normalised_scores(scores: Iterable[float]) -> List[float]:
    """把一组 BM25 分数压到 [0,1]（除以最大值），便于与图边权/校验分融合。"""
    vals = list(scores)
    mx = max(vals) if vals else 0.0
    if mx <= 0:
        return [0.0] * len(vals)
    return [v / mx for v in vals]
