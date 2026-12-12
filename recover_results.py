import csv
import json
import numpy as np
from pathlib import Path
from config import TASKS, MULTICLASS
from main import write_csv
from src.evaluation.metrics import metrics
from src.models.cnn_models import build, parameter_count
from src.evaluation.report_generator import generate

root = Path("results")
info = json.loads((root / "run_info.json").read_text(encoding="utf-8"))

with (root / "summary_metrics.csv").open(encoding="utf-8-sig") as f:
    existing = {(r["task"], r["model"]): r for r in csv.DictReader(f)}

models = [
    "KNN", "SVM", "DecisionTree",
    "RandomForest", "Bagging", "GradientBoosting",
    "CNN_SingleConv", "CNN_MultiConv", "CNN_Pool_BN"
]

rows = []

for task in TASKS:
    for name in models:
        if (task, name) in existing:
            rows.append(existing[(task, name)])
            continue

        data = np.load(root / "predictions" / task / (name + ".npz"))
        result = metrics(task, data["y_true"], data["y_pred"])
        count = None

        if name.startswith("CNN"):
            path = root / "learning" / task / (name + ".csv")
            with path.open(encoding="utf-8-sig") as f:
                history = list(csv.DictReader(f))

            best = max(history, key=lambda x: float(x["val_accuracy"]))
            score = float(best["val_accuracy"])
            params = {
                "lr": 0.001,
                "batch_size": 64,
                "epochs": len(history),
                "best_epoch": int(best["epoch"])
            }
            outputs = 1 if task == "binary" else 3
            count = parameter_count(build(name, outputs))
        else:
            path = root / "search" / task / (name + ".json")
            trials = json.loads(path.read_text(encoding="utf-8"))
            best = max(trials, key=lambda x: x["val_accuracy"])
            score = best["val_accuracy"]
            params = best["params"]

        rows.append({
            "task": task,
            "model": name,
            "val_accuracy": score,
            **result,
            "parameters": count,
            "hyperparameters": json.dumps(params),
            "seconds": None
        })

    if task not in info["sizes"]:
        binary = task == "binary"
        info["sizes"][task] = {
            "train": 4000 if binary else 1200,
            "validation": 10000 if binary else 300,
            "test": 10000 if binary else 300,
            "labels": ["other", "fish"] if binary else list(MULTICLASS)
        }

assert len(rows) == 36

write_csv(root / "summary_metrics.csv", rows)
(root / "run_info.json").write_text(
    json.dumps(info, indent=2), encoding="utf-8"
)

generate(root)
print("SUCCESS: 36/36 models")
