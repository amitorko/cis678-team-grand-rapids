"""Random Forest regularisation curve: how min_samples_leaf trades training fit against CV performance.

Keeps the main run's tuned hyperparameters and varies only min_samples_leaf. For each value it fits on
4 of the 5 predefined crash-grouped folds and records, averaged over the folds:
  * macro-F1 on the training folds and on the held-out fold (the train-vs-CV gap = overfitting)
  * held-out macro ROC-AUC, macro PR-AUC and log loss (probability quality, independent of argmax)
  * held-out per-class recall
The test set is not touched.

  python models/rf_regularization_curve.py --params-from results/rf/main

Writes results/rf/regularization/: curve.csv, curve.png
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
from sklearn.metrics import average_precision_score, f1_score, log_loss, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from random_forest import DATA, ROOT, build_pipeline  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--params-from", default="results/rf/main")
p.add_argument("--leaves", default="1,2,3,5,8,12,20,35,50,100")
p.add_argument("--n-estimators", type=int, default=150, help="same as the random search")
p.add_argument("--n-jobs", type=int, default=-1)
p.add_argument("--out", default="results/rf/regularization")
a = p.parse_args()

m = json.load(open(ROOT / a.params_from / "metrics.json"))
out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(DATA / "crss2024_occupants.csv")
F = json.load(open(DATA / "features.json"))
cat = list(F["categorical"])
num = F["numeric"] + F["binary"] + (F["context_other_vehicles"] if m["with_ctx"] else [])
if m["drop_borderline"]:
    cat = [c for c in cat if c not in F["borderline_features"]]
train = df[df[F["split_column"]] == "train"].reset_index(drop=True)
X, y, folds = train[cat + num], train[m["target"]].to_numpy(), train[F["cv_fold_column"]].to_numpy()
K = int(y.max()) + 1

rows = []
for leaf in [int(v) for v in a.leaves.split(",")]:
    t0 = time.time()
    fold_rows = []
    for f in sorted(np.unique(folds)):
        tr, va = folds != f, folds == f
        pipe = build_pipeline(cat, num, m["encoding"], a.n_estimators, a.n_jobs)
        pipe.set_params(**m["best_params"])
        pipe.set_params(clf__min_samples_leaf=leaf)
        pipe.fit(X[tr], y[tr])
        P = pipe.predict_proba(X[va])
        yp = P.argmax(1)
        Y = np.eye(K)[y[va]]
        fold_rows.append({
            "train_macro_f1": f1_score(y[tr], pipe.predict(X[tr]), average="macro"),
            "cv_macro_f1": f1_score(y[va], yp, average="macro"),
            "cv_macro_roc_auc": np.mean([roc_auc_score(Y[:, k], P[:, k]) for k in range(K)]),
            "cv_macro_pr_auc": np.mean([average_precision_score(Y[:, k], P[:, k]) for k in range(K)]),
            "cv_log_loss": log_loss(y[va], np.clip(P, 1e-15, 1), labels=range(K)),
            **{f"cv_recall_{k}": r for k, r in enumerate(recall_score(y[va], yp, labels=range(K),
                                                                      average=None, zero_division=0))},
        })
    D = pd.DataFrame(fold_rows)
    row = {"min_samples_leaf": leaf, **D.mean().to_dict(), "cv_macro_f1_std": D["cv_macro_f1"].std(ddof=0),
           "minutes": round((time.time() - t0) / 60, 1)}
    row["gap"] = row["train_macro_f1"] - row["cv_macro_f1"]
    rows.append(row)
    print(f"leaf {leaf:>4}: train F1 {row['train_macro_f1']:.4f}  CV F1 {row['cv_macro_f1']:.4f}  "
          f"gap {row['gap']:.4f}  ROC-AUC {row['cv_macro_roc_auc']:.4f}  PR-AUC {row['cv_macro_pr_auc']:.4f}  "
          f"({row['minutes']} min)", flush=True)
    pd.DataFrame(rows).to_csv(out / "curve.csv", index=False)   # saved after every value

C = pd.DataFrame(rows)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
ax = axes[0]
ax.plot(C.min_samples_leaf, C.train_macro_f1, "-o", color="#f47230", lw=2, ms=5, label="Training folds")
ax.plot(C.min_samples_leaf, C.cv_macro_f1, "-o", color="#257de0", lw=2, ms=5, label="Held-out fold (CV)")
ax.set_ylabel("Macro-F1")
ax.set_title("Fit vs generalisation", fontsize=9)
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
ax.plot(C.min_samples_leaf, C.cv_macro_pr_auc, "-o", color="#257de0", lw=2, ms=5)
ax.set_ylabel("CV macro PR-AUC")
ax.set_title("Probability ranking quality (CV)", fontsize=9)
for ax in axes:
    ax.set_xscale("log")
    ax.set_xlabel("min_samples_leaf (log scale)")
    ax.axvline(m["best_params"]["clf__min_samples_leaf"], color="#8c8c8c", ls="--", lw=1)
    ax.grid(color="#ececec", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle("Random Forest regularisation (other hyperparameters fixed at the tuned values; dashed = chosen)",
             fontsize=9)
fig.tight_layout()
fig.savefig(out / "curve.png", dpi=200)
print(f"-> {out}")
