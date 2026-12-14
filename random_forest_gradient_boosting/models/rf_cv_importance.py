"""Permutation importance on validation folds for a tuned Random Forest run.

For each of the 5 predefined crash-grouped folds: fit the run's best pipeline on the other 4
folds, then measure the drop in macro-F1 on the held-out fold when each original column is
shuffled. Importances are averaged over folds, so the test set is not used.

  python models/rf_cv_importance.py --run main

Writes into results/rf/<run>/: cv_permutation_importance.csv, cv_permutation_importance.png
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
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parent))
from random_forest import DATA, ROOT, SEED, build_pipeline  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", default="main")
p.add_argument("--repeats", type=int, default=5)
p.add_argument("--n-jobs", type=int, default=-1)
a = p.parse_args()

out = ROOT / "results" / "rf" / a.run
m = json.load(open(out / "metrics.json"))
t0 = time.time()

df = pd.read_csv(DATA / "crss2024_occupants.csv")
F = json.load(open(DATA / "features.json"))
target = m["target"]
cat = list(F["categorical"])
num = F["numeric"] + F["binary"] + (F["context_other_vehicles"] if m["with_ctx"] else [])
if m["drop_borderline"]:
    cat = [c for c in cat if c not in F["borderline_features"]]
features = cat + num

train = df[df[F["split_column"]] == "train"].reset_index(drop=True)
folds = train[F["cv_fold_column"]]

per_fold = []
for k in sorted(folds.unique()):
    fit, val = train[folds != k], train[folds == k]
    pipe = build_pipeline(cat, num, m["encoding"], m["n_estimators"], a.n_jobs)
    pipe.set_params(**m["best_params"])
    pipe.fit(fit[features], fit[target])
    pi = permutation_importance(pipe, val[features], val[target], scoring="f1_macro",
                                n_repeats=a.repeats, random_state=SEED, n_jobs=1)
    per_fold.append(pi.importances_mean)
    print(f"fold {k} done ({(time.time() - t0) / 60:.1f} min)", flush=True)

per_fold = np.array(per_fold)  # folds x features
imp = pd.DataFrame({"feature": features,
                    "importance_mean": per_fold.mean(0),
                    "importance_std_across_folds": per_fold.std(0)})
for i, k in enumerate(sorted(folds.unique())):
    imp[f"fold_{k}"] = per_fold[i]
imp = imp.sort_values("importance_mean", ascending=False)
imp.to_csv(out / "cv_permutation_importance.csv", index=False)

top = imp.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(top.feature, top.importance_mean, xerr=top.importance_std_across_folds, color="#4C72B0")
ax.set_xlabel("drop in validation macro-F1 when shuffled (mean ± sd over 5 folds)")
ax.set_title("Random Forest – permutation importance, 5-fold CV (top 20)")
fig.tight_layout()
fig.savefig(out / "cv_permutation_importance.png", dpi=150)
print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
