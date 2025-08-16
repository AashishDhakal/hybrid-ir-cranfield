from typing import Dict, List, Tuple
import math


def precision_at_k(predicted: List[str], relevant: List[str], k: int) -> float:
    if k == 0:
        return 0.0
    pred_k = predicted[:k]
    hits = sum(1 for d in pred_k if d in relevant)
    return hits / k


def recall_at_k(predicted: List[str], relevant: List[str], k: int) -> float:
    if not relevant:
        return 0.0
    pred_k = predicted[:k]
    hits = sum(1 for d in pred_k if d in relevant)
    return hits / len(relevant)


def average_precision(predicted: List[str], relevant: List[str]) -> float:
    if not relevant:
        return 0.0
    score = 0.0
    hits = 0
    for i, doc_id in enumerate(predicted, start=1):
        if doc_id in relevant:
            hits += 1
            score += hits / i
    return score / len(relevant)


def dcg_at_k(scores: List[float], k: int) -> float:
    return sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(scores[:k]))


def ndcg_at_k(predicted: List[str], rel_dict: Dict[str, int], k: int) -> float:
    gains = [rel_dict.get(doc_id, 0) for doc_id in predicted]
    ideal_gains = sorted(rel_dict.values(), reverse=True)
    dcg = dcg_at_k(gains, k)
    idcg = dcg_at_k(ideal_gains, k)
    return dcg / idcg if idcg > 0 else 0.0
