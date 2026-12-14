"""Cross-validated (out-of-fold) predictions for a tuned Random Forest run.

Re-fits the pipeline from `random_forest.py` with the run's best_params on the 5 predefined
crash-grouped folds and predicts each training row with the model that did not see it.
Per-class metrics and the confusion matrix then come from validation data, not the test set.

  python models/rf_cv_predictions.py --run main

Writes into results/rf/<run>/: cv_predictions.csv, cv_metrics.json, cv_confusion_matrix.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             accuracy_score, f1_score)
from sklearn.model_selection import PredefinedSplit, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from random_forest import DATA, ROOT, build_pipeline  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", default="main")
p.add_argument("--n-jobs", type=int, default=-1)
a = p.parse_args()

out = ROOT / "results" / "rf" / a.run
m = json.load(open(out / "metrics.json"))
t0 = time.time()

df = pd.read_csv(DATA / "crss2024_occupants.csv")
F = json.load(open(DATA / "features.json"))
target = m["target"]
labels = F["severity_labels"]
if target == "target_4class":
    labels = {"0": labels["0"], "1": labels["1"], "2": labels["2"], "3": "Serious or fatal (A+K)"}
class_ids = sorted(int(k) for k in labels)
class_names = [labels[str(k)] for k in class_ids]

cat = list(F["categorical"])
num = F["numeric"] + F["binary"] + (F["context_other_vehicles"] if m["with_ctx"] else [])
if m["drop_borderline"]:
    cat = [c for c in cat if c not in F["borderline_features"]]

train = df[df[F["split_column"]] == "train"].reset_index(drop=True)
X, y = train[cat + num], train[target]
folds = train[F["cv_fold_column"]]

pipe = build_pipeline(cat, num, m["encoding"], m["n_estimators"], a.n_jobs)
pipe.set_params(**m["best_params"])
proba = cross_val_predict(pipe, X, y, cv=PredefinedSplit(folds), method="predict_proba")
y_pred = np.array(class_ids)[proba.argmax(1)]

per_fold = [f1_score(y[folds == k], y_pred[folds == k], average="macro") for k in sorted(folds.unique())]
report = classification_report(y, y_pred, labels=class_ids, target_names=class_names,
                               output_dict=True, zero_division=0)
cm = confusion_matrix(y, y_pred, labels=class_ids)
res = {
    "run": a.run, "n_estimators": m["n_estimators"], "best_params": m["best_params"],
    "cv_macro_f1_per_fold": per_fold,
    "cv_macro_f1_mean": float(np.mean(per_fold)), "cv_macro_f1_std": float(np.std(per_fold)),
    "cv_pooled_macro_f1": float(f1_score(y, y_pred, average="macro")),
    "cv_weighted_f1": float(f1_score(y, y_pred, average="weighted")),
    "cv_accuracy": float(accuracy_score(y, y_pred)),
    "cv_per_class": {k: report[k] for k in class_names},
    "cv_confusion_matrix": cm.tolist(),
    "runtime_min": round((time.time() - t0) / 60, 1),
}
json.dump(res, open(out / "cv_metrics.json", "w"), indent=2)

pred = train[["id_casenum", "id_veh_no", "id_per_no", F["cv_fold_column"]]].copy()
pred["y_true"], pred["y_pred"] = y.values, y_pred
for i, k in enumerate(class_ids):
    pred[f"proba_{k}"] = proba[:, i]
pred.to_csv(out / "cv_predictions.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 7))
ConfusionMatrixDisplay(cm / cm.sum(1, keepdims=True), display_labels=class_names).plot(
    ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
ax.set_title("Random Forest – 5-fold CV (out-of-fold), row-normalised")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
fig.tight_layout()
fig.savefig(out / "cv_confusion_matrix.png", dpi=150)

print(f"CV macro-F1 {res['cv_macro_f1_mean']:.4f} ± {res['cv_macro_f1_std']:.4f} "
      f"(pooled {res['cv_pooled_macro_f1']:.4f})  accuracy {res['cv_accuracy']:.4f}  "
      f"({res['runtime_min']} min) -> {out}")
