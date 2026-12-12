"""Лабораторная №4, вариант 2: полный эксперимент CIFAR-100."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from config import TASKS, DATA_DIR, RESULTS_DIR
from src.data.cifar100_loader import load_cifar, make_task
from src.data.preprocessing import prepare_ml
from src.training.ml_trainer import fit_ml
from src.training.cnn_trainer import fit_cnn
from src.evaluation.metrics import metrics, matrices
from src.evaluation.visualization import confusion, comparisons, examples
from src.utils.seed import setup


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def run_task(task, output, epochs, batch_size, device, quick):
    folder = output/'plots'/task.name
    (folder/'confusion_matrices').mkdir(parents=True, exist_ok=True)
    (output/'predictions'/task.name).mkdir(parents=True, exist_ok=True)
    (output/'learning'/task.name).mkdir(parents=True, exist_ok=True)
    (output/'search'/task.name).mkdir(parents=True, exist_ok=True)
    rows, histories = [], {}
    def record(name, pred, score, params, elapsed, count=None):
        r={'task':task.name,'model':name, 'val_accuracy':score, **metrics(task.name,task.y_test,pred), 'parameters':count, 'hyperparameters':json.dumps(params), 'seconds':round(elapsed,2)}
        rows.append(r)
        confusion(task,name,pred,folder/'confusion_matrices'/f'{name}.png')
        np.savez_compressed(output/'predictions'/task.name/f'{name}.npz', test_ids=task.test_ids, y_true=task.y_test, y_pred=pred, confusion=matrices(task.name,task.y_test,pred,task.labels))
        print(f'{task.name:20s} {name:16s} val={score:.4f} test={r["accuracy"]:.4f}', flush=True)
    examples(task,folder/'examples.png')
    with threadpool_limits(limits=2):
        x=prepare_ml(task)
        for name,pred,score,params,elapsed,trials in fit_ml(task,x,quick):
            record(name,pred,score,params,elapsed)
            (output/'search'/task.name/f'{name}.json').write_text(json.dumps(trials,indent=2),encoding='utf-8')
        for name,pred,score,params,elapsed,count,h in fit_cnn(task,epochs,batch_size,device):
            record(name,pred,score,params,elapsed,count)
            histories[name]=h
            write_csv(output/'learning'/task.name/f'{name}.csv',h)
    comparisons(rows,histories,folder)
    return rows, {'train':len(task.y_train),'validation':len(task.y_val),'test':len(task.y_test),'labels':list(task.labels)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    p.add_argument('--quick', action='store_true',help='Одна конфигурация ML, 3 эпохи CNN; не финальный эксперимент')
    p.add_argument('--epochs',type=int,default=None)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--data-dir',type=Path,default=DATA_DIR)
    p.add_argument('--output',type=Path,default=RESULTS_DIR)
    args=p.parse_args()
    epochs=args.epochs if args.epochs is not None else (3 if args.quick else 20)
    if epochs<1 or args.batch_size<1: p.error('epochs и batch-size должны быть положительными')
    device=setup(args.device)
    dataset=load_cifar(args.data_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    rows, sizes=[],{}
    for name in dict.fromkeys(args.tasks):
        result, sizes[name]=run_task(make_task(dataset,name),args.output,epochs,args.batch_size,device,args.quick)
        rows.extend(result)
    write_csv(args.output/'summary_metrics.csv',rows)
    (args.output/'run_info.json').write_text(json.dumps({'dataset':'CIFAR-100','quick':args.quick,'epochs':epochs,'device':str(device),'sizes':sizes},indent=2),encoding='utf-8')
    from src.evaluation.report_generator import generate
    generate(args.output)

if __name__ == '__main__': main()
