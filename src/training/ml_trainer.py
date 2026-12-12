import time
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputClassifier
from src.models.classical_ml import models as classical
from src.models.ensemble_ml import models as ensembles
from src.evaluation.metrics import accuracy


def fit_ml(task, x, quick=False):
    tr, va, te = x
    for name, (base, grid) in (classical() | ensembles()).items():
        start = time.perf_counter()
        best, best_score, best_params = None, -1, None
        if quick:
            grid = {k: v[:1] for k, v in grid.items()}
        trials = []
        for params in ParameterGrid(grid):
            model = clone(base).set_params(**params)
            if task.name == 'multiclass_onehot':
                model = OneVsRestClassifier(model, n_jobs=1)
            elif task.name == 'multilabel':
                model = MultiOutputClassifier(model, n_jobs=1)
            model.fit(tr, task.y_train)
            pred = predict(model, va, task.name)
            score = accuracy(task.y_val, pred)
            trials.append({'params': params, 'val_accuracy': score})
            if score > best_score:
                best, best_score, best_params = model, score, params
        yield name, predict(best, te, task.name), best_score, best_params, time.perf_counter()-start, trials


def predict(model, x, task):
    if task == 'multiclass_onehot':
        # OneVsRest обучается непосредственно на индикаторах; argmax обеспечивает ровно одну 1.
        scores = model.decision_function(x) if hasattr(model, 'decision_function') else model.predict_proba(x)
        return np.eye(3, dtype=int)[np.argmax(scores, axis=1)]
    return model.predict(x)
