import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, multilabel_confusion_matrix


def accuracy(y, pred):
    return float(accuracy_score(y, pred))


def metrics(task, y, pred):
    acc = accuracy(y, pred)
    if task == 'multilabel':
        return {'accuracy': acc, 'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)), 'hamming_accuracy': float(np.mean(y == pred)), 'balanced_accuracy': None}
    if y.ndim == 2:
        y, pred = y.argmax(1), pred.argmax(1)
    return {'accuracy': acc, 'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)), 'hamming_accuracy': None, 'balanced_accuracy': float(balanced_accuracy_score(y, pred))}


def matrices(task, y, pred, labels):
    if task == 'multilabel':
        return multilabel_confusion_matrix(y, pred)
    if y.ndim == 2:
        y, pred = y.argmax(1), pred.argmax(1)
    return confusion_matrix(y, pred, labels=np.arange(len(labels)))
