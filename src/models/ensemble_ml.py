from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from config import SEED


def models():
    return {
        'RandomForest': (RandomForestClassifier(random_state=SEED, n_jobs=1), {'n_estimators': [60, 120], 'max_depth': [12, None]}),
        'Bagging': (BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED), random_state=SEED, n_jobs=1), {'n_estimators': [30, 60], 'max_samples': [.7, 1.0]}),
        'GradientBoosting': (HistGradientBoostingClassifier(random_state=SEED, early_stopping=False), {'max_iter': [60, 120], 'learning_rate': [.05, .1], 'max_leaf_nodes': [15]}),
    }
