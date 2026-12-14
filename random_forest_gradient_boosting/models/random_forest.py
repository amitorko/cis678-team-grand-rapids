"""Random Forest for CRSS 2024 occupant injury severity (CIS 678, Team Grand Rapids).

Follows the project proposal and preprocessed/README.md:
  * fixed splits: `split` (grouped by crash, 20% test) and `cv_fold` 0-4 for tuning
  * one-hot categoricals + training-fold median imputation inside the pipeline
  * class weighting, macro-F1 for model selection
  * test set used once, after hyperparameters are chosen

Usage (from the project root):
  # main model: tune on 5 CV folds, then evaluate on test
  python models/random_forest.py --run main

  # ablations reuse the main run's tuned hyperparameters (no re-tuning)
  python models/random_forest.py --run ctx            --with-ctx           --params-from results/rf/main
  python models/random_forest.py --run no_borderline  --drop-borderline    --params-from results/rf/main
  python models/random_forest.py --run ordinal        --encoding ordinal   --params-from results/rf/main
  python models/random_forest.py --run target4        --target target_4class --params-from results/rf/main

Outputs go to results/rf/<run>/ (see README in that folder after a run).
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "preprocessed"
SEED = 42

PARAM_SPACE = {
    "clf__class_weight": ["balanced", "balanced_subsample"],
    "clf__min_samples_leaf": [1, 5, 10, 25, 50],
    "clf__max_depth": [None, 20, 30],
    "clf__max_features": ["sqrt", 0.1, 0.2],
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="main", help="name of the output folder under results/rf/")
    p.add_argument("--target", default="target_5class", choices=["target_5class", "target_4class"])
    p.add_argument("--with-ctx", action="store_true", help="add the ctx_* other-vehicle features")
    p.add_argument("--drop-borderline", action="store_true", help="drop DEFORMED and M_HARM")
    p.add_argument("--encoding", default="onehot", choices=["onehot", "ordinal"])
    p.add_argument("--n-estimators", type=int, default=300, help="trees in the final model")
    p.add_argument("--search-estimators", type=int, default=150,
                   help="trees per model during the random search (ranking is stable; halves runtime)")
    p.add_argument("--n-iter", type=int, default=30, help="random-search configurations")
    p.add_argument("--params-from", help="reuse best_params from an earlier run folder instead of tuning")
    p.add_argument("--perm-repeats", type=int, default=5, help="permutation-importance repeats (0 = skip)")
    p.add_argument("--n-jobs", type=int, default=-1)
    return p.parse_args()


def build_pipeline(cat, num, encoding, n_estimators, n_jobs):
    if encoding == "onehot":
        cat_enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)
    else:  # raw CRSS codes as ordered integers; categories unseen in training -> -1
        cat_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    pre = ColumnTransformer([
        ("cat", cat_enc, cat),
        ("num", SimpleImputer(strategy="median"), num),
    ])
    clf = RandomForestClassifier(n_estimators=n_estimators, n_jobs=n_jobs, random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def main():
    a = parse_args()
    out = ROOT / "results" / "rf" / a.run
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = pd.read_csv(DATA / "crss2024_occupants.csv")
    F = json.load(open(DATA / "features.json"))
    labels = F["severity_labels"]
    if a.target == "target_4class":
        labels = {"0": labels["0"], "1": labels["1"], "2": labels["2"], "3": "Serious or fatal (A+K)"}
    class_ids = sorted(int(k) for k in labels)
    class_names = [labels[str(k)] for k in class_ids]

    cat = list(F["categorical"])
    num = F["numeric"] + F["binary"] + (F["context_other_vehicles"] if a.with_ctx else [])
    if a.drop_borderline:
        cat = [c for c in cat if c not in F["borderline_features"]]
    features = cat + num

    train = df[df[F["split_column"]] == "train"].reset_index(drop=True)
    test = df[df[F["split_column"]] == "test"].reset_index(drop=True)
    X_tr, y_tr = train[features], train[a.target]
    X_te, y_te = test[features], test[a.target]
    cv = PredefinedSplit(train[F["cv_fold_column"]])
    print(f"[{a.run}] train {len(train):,}  test {len(test):,}  features {len(features)} "
          f"({len(cat)} cat, {len(num)} num/binary)  target {a.target}  encoding {a.encoding}")

    pipe = build_pipeline(cat, num, a.encoding, a.n_estimators, a.n_jobs)

    # ---- model selection on the 5 training folds only ----
    if a.params_from:
        best_params = json.load(open(ROOT / a.params_from / "metrics.json"))["best_params"]
        pipe.set_params(**best_params)
        cvr = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring="f1_macro", return_train_score=True)
        cv_mean, cv_std = cvr["test_score"].mean(), cvr["test_score"].std()
        cv_train = cvr["train_score"].mean()
        print(f"reused params from {a.params_from}: {best_params}")
    else:
        pipe.set_params(clf__n_estimators=a.search_estimators)
        search = RandomizedSearchCV(pipe, PARAM_SPACE, n_iter=a.n_iter, scoring="f1_macro", cv=cv,
                                    refit=False, return_train_score=True, random_state=SEED,
                                    n_jobs=1, verbose=2)
        search.fit(X_tr, y_tr)
        res = pd.DataFrame(search.cv_results_)
        keep = ["params", "mean_test_score", "std_test_score", "mean_train_score",
                "mean_fit_time", "rank_test_score"]
        res[keep].sort_values("rank_test_score").to_csv(out / "cv_results.csv", index=False)
        best = res.loc[search.best_index_]
        best_params = search.best_params_
        cv_mean, cv_std, cv_train = best.mean_test_score, best.std_test_score, best.mean_train_score
        pipe.set_params(**best_params, clf__n_estimators=a.n_estimators)
    print(f"CV macro-F1 {cv_mean:.4f} ± {cv_std:.4f}   (train {cv_train:.4f})")

    # ---- refit on all training data (with OOB estimate), then the single test evaluation ----
    pipe.set_params(clf__oob_score=True)
    pipe.fit(X_tr, y_tr)
    clf = pipe.named_steps["clf"]
    oob_pred = clf.classes_[clf.oob_decision_function_.argmax(1)]
    oob_f1 = f1_score(y_tr, oob_pred, average="macro")
    train_f1 = f1_score(y_tr, pipe.predict(X_tr), average="macro")

    proba = pipe.predict_proba(X_te)
    y_pred = clf.classes_[proba.argmax(1)]
    report = classification_report(y_te, y_pred, labels=class_ids, target_names=class_names,
                                   output_dict=True, zero_division=0)
    metrics = {
        "run": a.run, "target": a.target, "encoding": a.encoding, "with_ctx": a.with_ctx,
        "drop_borderline": a.drop_borderline, "n_features_in": len(features),
        "n_features_after_encoding": int(pipe.named_steps["pre"].transform(X_tr.head(1)).shape[1]),
        "best_params": best_params, "n_estimators": a.n_estimators,
        "search_estimators": None if a.params_from else a.search_estimators, "params_from": a.params_from,
        "cv_macro_f1_mean": float(cv_mean), "cv_macro_f1_std": float(cv_std),
        "cv_train_macro_f1": float(cv_train),
        "full_train_macro_f1": float(train_f1), "oob_macro_f1": float(oob_f1),
        "test_macro_f1": float(f1_score(y_te, y_pred, average="macro")),
        "test_weighted_f1": float(f1_score(y_te, y_pred, average="weighted")),
        "test_accuracy": float(accuracy_score(y_te, y_pred)),
        "test_per_class": {k: report[k] for k in class_names},
        "runtime_min": None,
    }

    # ---- predictions in a shared format for the cross-model comparison ----
    pred = test[["id_casenum", "id_veh_no", "id_per_no"]].copy()
    pred["y_true"], pred["y_pred"] = y_te.values, y_pred
    for i, c in enumerate(clf.classes_):
        pred[f"proba_{c}"] = proba[:, i]
    pred.to_csv(out / "predictions_test.csv", index=False)

    # ---- confusion matrices (counts and row-normalised = recall per class) ----
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    short = [n.split(" (")[0] for n in class_names]
    for ax, norm, title in [(axes[0], None, "counts"), (axes[1], "true", "row-normalised (recall)")]:
        ConfusionMatrixDisplay(confusion_matrix(y_te, y_pred, labels=class_ids, normalize=norm),
                               display_labels=short).plot(ax=ax, cmap="Blues", colorbar=False,
                                                          values_format=".2f" if norm else "d")
        ax.set_title(f"Random Forest – test, {title}")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ---- permutation importance on the test set (original columns, macro-F1 drop) ----
    if a.perm_repeats > 0:
        pi = permutation_importance(pipe, X_te, y_te, scoring="f1_macro", n_repeats=a.perm_repeats,
                                    random_state=SEED, n_jobs=1)
        imp = pd.DataFrame({"feature": features, "importance_mean": pi.importances_mean,
                            "importance_std": pi.importances_std}).sort_values("importance_mean",
                                                                               ascending=False)
        imp.to_csv(out / "permutation_importance.csv", index=False)
        top = imp.head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(top.feature, top.importance_mean, xerr=top.importance_std, color="#4C72B0")
        ax.set_xlabel("drop in test macro-F1 when shuffled")
        ax.set_title("Random Forest – permutation importance (top 20)")
        fig.tight_layout()
        fig.savefig(out / "permutation_importance.png", dpi=150)
        plt.close(fig)

    metrics["runtime_min"] = round((time.time() - t0) / 60, 1)
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2, default=str)
    print(classification_report(y_te, y_pred, labels=class_ids, target_names=class_names,
                                digits=3, zero_division=0))
    print(f"test macro-F1 {metrics['test_macro_f1']:.4f}  accuracy {metrics['test_accuracy']:.4f}  "
          f"OOB macro-F1 {oob_f1:.4f}  full-train macro-F1 {train_f1:.4f}  "
          f"({metrics['runtime_min']} min) -> {out}")


if __name__ == "__main__":
    main()
