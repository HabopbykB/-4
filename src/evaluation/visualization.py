import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from src.evaluation.metrics import matrices


def confusion(task, model, pred, path):
    m = matrices(task.name, task.y_test, pred, task.labels)
    multi = task.name == 'multilabel'
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5)) if multi else plt.subplots(figsize=(5, 4.3))
    for i, ax in enumerate(np.atleast_1d(axes).ravel()):
        a = m[i] if multi else m
        names = ['0', '1'] if multi else task.labels
        ax.imshow(a, cmap='Blues', vmin=0)
        for (r,c), v in np.ndenumerate(a):
            ax.text(c,r,str(v),ha='center',va='center',color='white' if v > a.max()/2 else 'black')
        ax.set_xticks(range(len(names)), names, rotation=25, ha='right')
        ax.set_yticks(range(len(names)), names)
        ax.set(xlabel='Prediction', ylabel='Actual')
        if multi: ax.set_title(task.labels[i].replace('_',' '), fontsize=9)
    fig.suptitle(model); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def comparisons(rows, histories, folder):
    names = [r['model'] for r in rows]
    fig, ax = plt.subplots(figsize=(9,4.6))
    vals = [r['accuracy'] for r in rows]
    bars = ax.barh(names, vals); ax.set(xlim=(0,1.12), xlabel='Test accuracy')
    ax.bar_label(bars, fmt='%.3f'); ax.invert_yaxis(); fig.tight_layout(); fig.savefig(folder/'accuracy_comparison.png', dpi=150); plt.close(fig)
    if histories:
        fig, axes = plt.subplots(2, len(histories), figsize=(12,6), squeeze=False)
        for i,(name, h) in enumerate(histories.items()):
            for j, field in enumerate(['loss','accuracy']):
                ax=axes[j,i]
                for split in ['train','val']:
                    ax.plot([v['epoch'] for v in h],[v[f'{split}_{field}'] for v in h],label=split)
                ax.set(title=name if j==0 else '', xlabel='Epoch', ylabel=field); ax.legend(fontsize=8); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(folder/'cnn_learning_curves.png', dpi=150); plt.close(fig)
        nn = [r for r in rows if r['parameters'] is not None]
        fig, ax = plt.subplots(figsize=(8,3.8)); bars=ax.barh([r['model'] for r in nn],[r['parameters'] for r in nn]); ax.bar_label(bars, padding=3); ax.margins(x=.2); ax.set_xlabel('Trainable parameters'); fig.tight_layout(); fig.savefig(folder/'cnn_parameters_comparison.png', dpi=150); plt.close(fig)


def examples(task, path):
    fig, axes = plt.subplots(2,5,figsize=(10,4))
    # Показываем несколько примеров каждого класса; источник только Train.
    y = task.y_train if task.y_train.ndim == 1 else task.y_train[:, -3:].argmax(1)
    rng=np.random.default_rng(42)
    ix = []
    for k in range(10):
        c=k % len(np.unique(y)); ix.append(rng.choice(np.flatnonzero(y==c)))
    for ax,i in zip(axes.ravel(),ix):
        ax.imshow(task.x_train[i]); ax.set_title(str(y[i])); ax.axis('off')
    fig.tight_layout(); fig.savefig(path,dpi=130); plt.close(fig)
