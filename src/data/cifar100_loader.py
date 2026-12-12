"""Загрузка официальных fine/coarse labels и формирование задач варианта 2."""
import hashlib
import pickle
import tarfile
import urllib.request
from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import train_test_split
from config import URL, MD5, SEED, MULTICLASS, MULTILABEL, SUPERCLASSES, BINARY_SUPERCLASS

@dataclass
class Task:
    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    labels: tuple
    # Индексы в исходном test для воспроизводимости.
    test_ids: np.ndarray


def load_cifar(root):
    root.mkdir(parents=True, exist_ok=True)
    folder = root / 'cifar-100-python'
    if not all((folder / n).is_file() for n in ('train', 'test', 'meta')):
        archive = root / 'cifar-100-python.tar.gz'
        if not archive.exists():
            tmp = archive.with_suffix('.part')
            print('Downloading CIFAR-100...', flush=True)
            urllib.request.urlretrieve(URL, tmp)
            tmp.replace(archive)
        with archive.open('rb') as f:
            h = hashlib.md5()
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
            digest = h.hexdigest()
        if digest != MD5:
            raise ValueError(f'Некорректный архив: {archive}; удалите и скачайте заново.')
        folder.mkdir(exist_ok=True)
        with tarfile.open(archive, 'r:gz') as tar:
            for name in ('train', 'test', 'meta'):
                member = tar.getmember(f'cifar-100-python/{name}')
                with tar.extractfile(member) as f, (folder / name).open('wb') as out:
                    import shutil
                    shutil.copyfileobj(f, out)
    def read(name):
        with (folder / name).open('rb') as f:
            return pickle.load(f, encoding='latin1')
    meta = read('meta')
    def split(name):
        d = read(name)
        return (np.asarray(d['data'], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1),
                np.asarray(d['fine_labels']), np.asarray(d['coarse_labels']))
    return split('train'), split('test'), meta['fine_label_names'], meta['coarse_label_names']


def make_task(dataset, name):
    train, test, fine_names, coarse_names = dataset
    def select(split):
        x, fine, coarse = split
        if name == 'binary':
            ids = np.arange(len(x))
            y = (coarse == coarse_names.index(BINARY_SUPERCLASS)).astype(int)
            labels = ('other', 'fish')
        else:
            labels = MULTILABEL if name == 'multilabel' else MULTICLASS
            chosen = [fine_names.index(c) for c in labels]
            ids = np.flatnonzero(np.isin(fine, chosen))
            y = np.array([chosen.index(i) for i in fine[ids]])
        strat = y.copy()
        if name == 'multiclass_onehot':
            y = np.eye(3, dtype=np.int64)[y]
        if name == 'multilabel':
            super_ids = [coarse_names.index(c) for c in SUPERCLASSES]
            coarse_y = np.stack([coarse[ids] == i for i in super_ids], axis=1).astype(int)
            y = np.concatenate([coarse_y, np.eye(3, dtype=np.int64)[y]], axis=1)
            labels = SUPERCLASSES + MULTILABEL
            assert np.all(y[:, :3].sum(1) == 1)
        return ids, y, strat, labels
    ids, y, strat, labels = select(train)
    a, b = train_test_split(np.arange(len(ids)), test_size=.2, stratify=strat, random_state=SEED)
    if name == 'binary':
        # Балансируем только train, оставляем validation и test естественными.
        rng = np.random.default_rng(SEED)
        pos, neg = a[strat[a] == 1], a[strat[a] == 0]
        a = rng.permutation(np.r_[pos, rng.choice(neg, len(pos), replace=False)])
    ti, ty, _, _ = select(test)
    return Task(name, train[0][ids[a]], y[a], train[0][ids[b]], y[b], test[0][ti], ty, labels, ti)
