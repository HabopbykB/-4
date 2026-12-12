"""Автономная проверка четырёх задач; НЕ эксперимент на CIFAR-100."""
import tempfile
from pathlib import Path
import numpy as np
from config import TASKS, MULTICLASS, MULTILABEL, SUPERCLASSES
from src.data.cifar100_loader import make_task
from src.utils.seed import setup
from main import run_task


def main():
    fine=list(MULTICLASS+MULTILABEL+('aquarium_fish','flatfish','apple','pear','orange'))
    coarse=['fish',*SUPERCLASSES,'fruit_and_vegetables']
    mapping=np.array([0,0,0,1,2,3,0,0,4,4,4])
    rng=np.random.default_rng(42)
    def split(n):
        y=np.repeat(np.arange(len(fine)),n)
        x=rng.integers(0,256,(len(y),32,32,3),dtype=np.uint8)
        return x,y,mapping[y]
    dataset=(split(12),split(4),fine,coarse)
    device=setup('cpu')
    with tempfile.TemporaryDirectory() as d:
        for name in TASKS:
            task=make_task(dataset,name)
            if name=='multilabel': assert np.all(task.y_train.sum(1)==2)
            if name=='multiclass_onehot': assert np.all(task.y_train.sum(1)==1)
            rows,_=run_task(task,Path(d),1,16,device,True)
            assert len(rows)==9 and all(0<=r['accuracy']<=1 for r in rows)
            assert len(list((Path(d)/'plots'/name/'confusion_matrices').glob('*.png')))==9
    print('PASS: 4 задачи, 36 моделей, метрики и графики; синтетические данные.')

if __name__=='__main__': main()
