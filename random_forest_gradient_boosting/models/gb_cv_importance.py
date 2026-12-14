"""Permutation importance on validation folds for a tuned Gradient Boosting run.

Same protocol as models/rf_cv_importance.py, so the two rankings are comparable:
for each of the 5 predefined crash-grouped folds, fit the run's best pipeline on the other 4
folds, then measure the drop in macro-F1 on the held-out fold when each original column is
shuffled. Importances are averaged over folds; the test set is not used.

  python models/gb_cv_importance.py --run main

Writes into results/gb/<run>/: cv_permutation_importance.csv, cv_permutation_importance.png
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
from gradient_boosting import DATA, ROOT, SEED, build_pipeline, class_weights  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", default="main")
p.add_argument("--repeats", type=int, default=5)
p.add_argument("--n-jobs", type=int, default=1, help="parallel permutation jobs (the booster itself uses all cores)")
a = p.parse_args()

out = ROOT / "results" / "gb" / a.run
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
weights = class_weights(train[target].to_numpy())
params = {**m["best_params"], "clf__class_weight": weights[m["best_params"]["clf__class_weight"]]}

per_fold = []
for k in sorted(folds.unique()):
    fit, val = train[folds != k], train[folds == k]
    pipe = build_pipeline(cat, num)
    pipe.set_params(**params)
    pipe.fit(fit[features], fit[target])
    pi = permutation_importance(pipe, val[features], val[target], scoring="f1_macro",
                                n_repeats=a.repeats, random_state=SEED, n_jobs=a.n_jobs)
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
ax.barh(top.feature, top.importance_mean, xerr=top.importance_std_across_folds, color="#f47230")
ax.set_xlabel("drop in validation macro-F1 when shuffled (mean ± sd over 5 folds)")
ax.set_title("Gradient Boosting – permutation importance, 5-fold CV (top 20)")
fig.tight_layout()
fig.savefig(out / "cv_permutation_importance.png", dpi=150)
print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
