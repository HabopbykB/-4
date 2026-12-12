from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from config import SEED


def models():
    return {
        'KNN': (KNeighborsClassifier(n_jobs=1), {'n_neighbors': [3, 7], 'weights': ['uniform', 'distance']}),
        'SVM': (SVC(kernel='rbf', random_state=SEED), {'C': [1, 10], 'gamma': ['scale', .001]}),
        'DecisionTree': (DecisionTreeClassifier(random_state=SEED), {'max_depth': [8, 16, None], 'min_samples_leaf': [1, 5]}),
    }
