import numpy as np


def ndcg_at_k(ranked: list[str], rel: dict[str, int], k: int = 10) -> float:
    gains = [rel.get(d, 0) for d in ranked[:k]]
    dcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mrr(ranked: list[str], rel: dict[str, int], k: int = 100) -> float:
    for i, d in enumerate(ranked[:k]):
        if rel.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(ranked, rel, k=100):
    r = [d for d, g in rel.items() if g > 0]
    return len(set(ranked[:k]) & set(r)) / len(r) if r else 0.0
