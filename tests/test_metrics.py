from app.benchmarks import precision_at_k, recall_at_k, average_precision, ndcg_at_k


def test_precision_recall_ap_ndcg_basic():
    predicted = ["1", "2", "3", "4", "5"]
    relevant = ["2", "4", "6"]
    rel_dict = {"2": 3, "4": 2, "6": 1}

    assert abs(precision_at_k(predicted, relevant, 2) - 0.5) < 1e-6
    assert abs(recall_at_k(predicted, relevant, 5) - (2 / 3)) < 1e-6
    ap = average_precision(predicted, relevant)
    assert 0 < ap <= 1
    nd = ndcg_at_k(predicted, rel_dict, 5)
    assert 0 <= nd <= 1
