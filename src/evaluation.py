
import numpy as np


def evaluate_model(y_true, y_pred):

    TP = np.sum((y_pred == 1) & (y_true == 1))
    TN = np.sum((y_pred == 0) & (y_true == 0))
    FP = np.sum((y_pred == 1) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))

    confusion_matrix = np.array([
        [TN, FP],
        [FN, TP]
    ])

    accuracy = np.mean(y_true == y_pred)

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0

    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0
    )

    return confusion_matrix, accuracy, precision, recall, f1_score
