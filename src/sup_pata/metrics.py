"""Evaluation metrics (notebook cell 33).

Port notes:
- `evaluate` hard-coded the CIFAR-10-LT head/mid/tail split and raised for anything
  else. `dataset_type=None` now skips the head/mid/tail accuracies (used for Motorbike).
- G-Mean is computed as in the notebook, `sqrt(prod(per-class recall))`. That is neither
  the thesis formula (sqrt(TPR * TNR)) nor the usual C-th root of the product, so it
  shrinks quickly with the number of classes. It is kept unchanged because the thesis
  G-Mean column (0.0 to 0.35 on 5 classes) looks like it came from this formula.
- The second, identical copy of `calculate_errors` was dropped.
"""
import builtins

import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix, precision_recall_fscore_support, f1_score, balanced_accuracy_score,
    accuracy_score, cohen_kappa_score, matthews_corrcoef, classification_report,
    roc_auc_score, roc_curve, auc
)


def _printer(verbose):
    return builtins.print if verbose else (lambda *args, **kwargs: None)


def evaluate(y_pred, y_true, dataset_type='CIFAR-10 LT', verbose=True):
    y_pred = np.array(y_pred)
    y_true = np.array(y_true)
    num_classes = len(np.unique(y_true))

    # Split classes into Head / Mid / Tail by dataset type
    if dataset_type == 'CIFAR-10 LT':
        head_classes = list(range(3))
        mid_classes = list(range(3, 7))
        tail_classes = list(range(7, 10))
    elif dataset_type == 'CIFAR-100 LT':
        head_classes = list(range(36))
        mid_classes = list(range(36, 71))
        tail_classes = list(range(71, 100))
    elif dataset_type is None:
        head_classes = mid_classes = tail_classes = None
    else:
        raise ValueError("Unknown dataset type. Please choose 'CIFAR-10 LT', 'CIFAR-100 LT' or None.")

    print = _printer(verbose)

    if num_classes <= 20:
        conf_matrix = confusion_matrix(y_true, y_pred)
        print("Confusion Matrix:")
        print(conf_matrix)

    # Per-class precision, recall, f-score and support
    precision, recall, fscore, support = precision_recall_fscore_support(y_true, y_pred)
    print(f"{precision=}")
    print(f"{recall=}")
    print(f"{fscore=}")
    print(f"{support=}")

    # Overall metrics
    micro_f1 = f1_score(y_true, y_pred, average='micro')
    macro_f1 = f1_score(y_true, y_pred, average='macro')

    print(f"Micro-F1: {micro_f1}")
    print(f"Macro-F1: {macro_f1}")

    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    print(f"Balanced Accuracy: {balanced_acc}")

    accuracy = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {accuracy}")

    cohen_kappa = cohen_kappa_score(y_true, y_pred)
    print(f"Cohen's Kappa: {cohen_kappa}")

    mcc = matthews_corrcoef(y_true, y_pred)
    print(f"Matthews Correlation Coefficient (MCC): {mcc}")

    gmean = np.sqrt(recall.prod())
    print(f"G-Mean: {gmean}")

    if len(np.unique(y_true)) == 2:
        roc_auc = roc_auc_score(y_true, y_pred)
        print(f"ROC AUC: {roc_auc}")

        fpr, tpr, thresholds = roc_curve(y_true, y_pred)
        roc_auc_value = auc(fpr, tpr)
        print(f"ROC AUC (calculated from curve): {roc_auc_value}")

    # Accuracy per Head / Mid / Tail group
    def compute_group_accuracy(classes):
        mask = np.isin(y_true, classes)

        return accuracy_score(y_true[mask], y_pred[mask])

    if head_classes is not None:
        head_accuracy = compute_group_accuracy(head_classes)
        mid_accuracy = compute_group_accuracy(mid_classes)
        tail_accuracy = compute_group_accuracy(tail_classes)

        print(f"Head Accuracy: {head_accuracy}")
        print(f"Mid Accuracy: {mid_accuracy}")
        print(f"Tail Accuracy: {tail_accuracy}")

    metrics_dict = {
        'micro_f1': micro_f1,
        'macro_f1': macro_f1,
        'balanced_acc': balanced_acc,
        'accuracy': accuracy,
        'cohen_kappa': cohen_kappa,
        'mcc': mcc,
        'gmean': gmean,
    }
    if head_classes is not None:
        metrics_dict.update({
            'head_accuracy': head_accuracy,
            'mid_accuracy': mid_accuracy,
            'tail_accuracy': tail_accuracy
        })

    return metrics_dict


def calculate_errors(y_pred, y_true):
    y_pred, y_true = torch.tensor(y_pred, dtype=torch.float32), torch.tensor(y_true, dtype=torch.float32)
    labels = torch.unique(y_true)
    errors = {}

    mse_loss = torch.nn.MSELoss()
    mae_loss = torch.nn.L1Loss()

    for label in labels:
        # values for the current label
        mask = y_true == label
        y_true_label = y_true[mask]
        y_pred_label = y_pred[mask]

        # MSE
        mse = mse_loss(y_pred_label, y_true_label).item()

        # MAE
        mae = mae_loss(y_pred_label, y_true_label).item()

        # store
        errors[int(label.item())] = {'MSE': mse, 'MAE': mae}

    # MSE and MAE over all samples
    total_mse = mse_loss(y_pred, y_true).item()
    total_mae = mae_loss(y_pred, y_true).item()

    errors['total'] = {'MSE': total_mse, 'MAE': total_mae}

    return errors

