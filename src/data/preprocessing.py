"""Компактные признаки: цвет, грубая пространственная структура, HOG."""
import numpy as np
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler


def features(images):
    rows = []
    for im in images:
        x = im.astype(np.float32) / 255
        small = x.reshape(8, 4, 8, 4, 3).mean(axis=(1, 3)).ravel()
        hist = np.concatenate([np.histogram(x[:, :, c], bins=8, range=(0, 1))[0] / 1024 for c in range(3)])
        gray = x @ np.array([.299, .587, .114], dtype=np.float32)
        h = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)
        rows.append(np.r_[small, hist, h])
    return np.asarray(rows, dtype=np.float32)


def prepare_ml(task):
    scaler = StandardScaler()
    tr = scaler.fit_transform(features(task.x_train))
    return tr, scaler.transform(features(task.x_val)), scaler.transform(features(task.x_test))
