import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef, recall_score

from sup_pata.metrics import evaluate


def test_evaluate_matches_sklearn():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 10, size=500)
    y_pred = np.where(rng.random(500) < 0.6, y_true, rng.integers(0, 10, size=500))

    m = evaluate(y_pred, y_true, verbose=False)
    assert np.isclose(m["accuracy"], accuracy_score(y_true, y_pred))
    assert np.isclose(m["macro_f1"], f1_score(y_true, y_pred, average="macro"))
    assert np.isclose(m["micro_f1"], f1_score(y_true, y_pred, average="micro"))
    assert np.isclose(m["balanced_acc"], balanced_accuracy_score(y_true, y_pred))
    assert np.isclose(m["mcc"], matthews_corrcoef(y_true, y_pred))
    # notebook G-Mean: sqrt of the product of per-class recalls
    recall = recall_score(y_true, y_pred, average=None)
    assert np.isclose(m["gmean"], np.sqrt(recall.prod()))

    head = np.isin(y_true, [0, 1, 2])
    tail = np.isin(y_true, [7, 8, 9])
    assert np.isclose(m["head_accuracy"], accuracy_score(y_true[head], y_pred[head]))
    assert np.isclose(m["tail_accuracy"], accuracy_score(y_true[tail], y_pred[tail]))


def test_evaluate_without_group_split():
    y_true = [0, 1, 2, 3, 4, 0, 1]
    y_pred = [0, 1, 2, 3, 0, 0, 2]
    m = evaluate(y_pred, y_true, dataset_type=None, verbose=False)
    assert "head_accuracy" not in m
    assert np.isclose(m["accuracy"], 5 / 7)
