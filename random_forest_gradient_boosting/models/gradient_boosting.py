"""Gradient Boosting (HistGradientBoostingClassifier) for CRSS 2024 occupant injury severity.

Same protocol as models/random_forest.py, so the two are directly comparable:
  * the shared crash-grouped `cv_fold` 0-4 for tuning (PredefinedSplit), macro-F1 as selection metric
  * class weighting against the imbalance
  * the test set is NOT touched unless --test is given (the team evaluates on test once, at the end)

Model choices:
  * categoricals use the booster's native categorical splits (ordinal codes, rare levels < 20 grouped),
    no one-hot; missing numerics are handled natively (no imputation)
  * early stopping on a 10% slice of the training folds picks the number of boosting rounds
    (that slice is random, not crash-grouped; it only decides when to stop, never the reported scores)
  * class weights: "balanced" (inverse frequency) or a milder inverse-square-root weighting

Usage (from the project root):
  python models/gradient_boosting.py --run main                 # tune (random search) + CV predictions
  python models/gradient_boosting.py --run ctx --with-ctx --params-from results/gb/main
  python models/gradient_boosting.py --run main --params-from results/gb/main --test   # final test, once

Writes into results/gb/<run>/:
  metrics.json         params, CV macro-F1 (mean/std, train), boosting rounds used
  cv_results.csv       the random search (when tuning)
  cv_predictions.csv   out-of-fold predictions in the shared format -> models/evaluate.py
  predictions_test.csv only with --test
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "preprocessed"
SEED = 42
ID_COLS = ["id_casenum", "id_veh_no", "id_per_no"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="main", help="output folder under results/gb/")
    p.add_argument("--target", default="target_5class", choices=["target_5class", "target_4class"])
    p.add_argument("--with-ctx", action="store_true", help="add the ctx_* other-vehicle features")
    p.add_argument("--drop-borderline", action="store_true", help="drop DEFORMED and M_HARM")
    p.add_argument("--n-iter", type=int, default=30, help="random-search configurations")
    p.add_argument("--params-from", help="reuse best_params from an earlier run folder instead of tuning")
    p.add_argument("--test", action="store_true", help="also fit on all training rows and predict the test set")
    p.add_argument("--threads", type=int, default=0, help="OpenMP threads (0 = all cores)")
    return p.parse_args()


def class_weights(y):
    """Two weighting schemes; dict keys must be ints for scikit-learn."""
    counts = np.bincount(y)
    inv_sqrt = (counts.max() / counts) ** 0.5
    return {"balanced": "balanced", "inv_sqrt": {int(k): float(w) for k, w in enumerate(inv_sqrt)}}


def build_pipeline(cat, num):
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, min_frequency=20), cat),
        ("num", "passthrough", num),
    ], verbose_feature_names_out=False)
    clf = HistGradientBoostingClassifier(
        categorical_features=[True] * len(cat) + [False] * len(num),
        max_iter=1000, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
        scoring="loss", random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def search_space(weights):
    return {
        "clf__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "clf__max_leaf_nodes": [15, 31, 63, 127],
        "clf__min_samples_leaf": [20, 50, 100, 200],
        "clf__l2_regularization": [0.0, 0.1, 1.0, 10.0],
        "clf__max_features": [0.3, 0.5, 1.0],
        "clf__class_weight": list(weights.values()),
    }


def describe(params, weights):
    """JSON-friendly params: the class-weight dict is stored by its scheme name."""
    out = dict(params)
    for name, w in weights.items():
        if out.get("clf__class_weight") == w:
            out["clf__class_weight"] = name
    return out


def write_predictions(rows, y, P, path, fold_col=None):
    pred = rows[ID_COLS + ([fold_col] if fold_col else [])].copy()
    if fold_col:
        pred = pred.rename(columns={fold_col: "cv_fold"})
    pred["y_true"], pred["y_pred"] = y, P.argmax(1)
    for k in range(P.shape[1]):
        pred[f"proba_{k}"] = P[:, k]
    pred.to_csv(path, index=False)


def main():
    a = parse_args()
    if a.threads:   # cap the booster's OpenMP threads (e.g. while another job shares the CPUs)
        from threadpoolctl import threadpool_limits
        threadpool_limits(a.threads, user_api="openmp")

    out = ROOT / "results" / "gb" / a.run
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = pd.read_csv(DATA / "crss2024_occupants.csv")
    F = json.load(open(DATA / "features.json"))
    cat = list(F["categorical"])
    num = F["numeric"] + F["binary"] + (F["context_other_vehicles"] if a.with_ctx else [])
    if a.drop_borderline:
        cat = [c for c in cat if c not in F["borderline_features"]]
    features = cat + num
    fold_col = F["cv_fold_column"]
    train = df[df[F["split_column"]] == "train"].reset_index(drop=True)
    X, y = train[features], train[a.target].to_numpy()
    folds = train[fold_col].to_numpy()
    cv = PredefinedSplit(folds)
    weights = class_weights(y)
    print(f"[gb/{a.run}] train {len(train):,}  features {len(features)} ({len(cat)} cat, {len(num)} num)  "
          f"target {a.target}", flush=True)

    pipe = build_pipeline(cat, num)

    # ---- model selection on the 5 training folds only ----
    if a.params_from:
        src = ROOT / a.params_from
        if (src / "metrics.json").exists():
            best = json.load(open(src / "metrics.json"))["best_params"]
        else:   # resume: the search finished (cv_results.csv) but the run stopped before metrics.json
            import ast
            best = ast.literal_eval(pd.read_csv(src / "cv_results.csv")["params"].iloc[0])
        best_params = {**best, "clf__class_weight": weights[best["clf__class_weight"]]}
        print(f"reused params from {a.params_from}: {best}")
    else:
        search = RandomizedSearchCV(pipe, search_space(weights), n_iter=a.n_iter, scoring="f1_macro", cv=cv,
                                    refit=False, return_train_score=True, random_state=SEED, n_jobs=1, verbose=2)
        search.fit(X, y)
        res = pd.DataFrame(search.cv_results_)
        res["params"] = res["params"].map(lambda p: describe(p, weights))
        keep = ["params", "mean_test_score", "std_test_score", "mean_train_score", "mean_fit_time",
                "rank_test_score"]
        res[keep].sort_values("rank_test_score").to_csv(out / "cv_results.csv", index=False)
        best_params = search.best_params_
    pipe.set_params(**best_params)

    # ---- out-of-fold predictions with the chosen params (feeds models/evaluate.py) ----
    cvr = cross_validate(pipe, X, y, cv=cv, scoring="f1_macro", return_train_score=True,
                         return_estimator=True, return_indices=True)
    K = int(y.max()) + 1
    P = np.zeros((len(y), K))
    for est, idx in zip(cvr["estimator"], cvr["indices"]["test"]):
        P[idx] = est.predict_proba(X.iloc[idx])
    write_predictions(train, y, P, out / "cv_predictions.csv", fold_col)
    rounds = [int(e.named_steps["clf"].n_iter_) for e in cvr["estimator"]]

    metrics = {
        "run": a.run, "model": "HistGradientBoostingClassifier", "target": a.target, "with_ctx": a.with_ctx,
        "drop_borderline": a.drop_borderline, "n_features_in": len(features),
        "best_params": describe(best_params, weights), "params_from": a.params_from,
        "class_weight_inv_sqrt": weights["inv_sqrt"],
        "cv_macro_f1_per_fold": cvr["test_score"].tolist(),
        "cv_macro_f1_mean": float(cvr["test_score"].mean()), "cv_macro_f1_std": float(cvr["test_score"].std()),
        "cv_train_macro_f1": float(cvr["train_score"].mean()),
        "cv_pooled_macro_f1": float(f1_score(y, P.argmax(1), average="macro")),
        "boosting_rounds_per_fold": rounds,
    }
    print(f"CV macro-F1 {metrics['cv_macro_f1_mean']:.4f} ± {metrics['cv_macro_f1_std']:.4f}  "
          f"(train {metrics['cv_train_macro_f1']:.4f})  rounds {rounds}", flush=True)

    # ---- optional single test evaluation ----
    if a.test:
        test = df[df[F["split_column"]] == "test"].reset_index(drop=True)
        pipe.fit(X, y)
        Pt = pipe.predict_proba(test[features])
        write_predictions(test, test[a.target].to_numpy(), Pt, out / "predictions_test.csv")
        metrics["test_macro_f1"] = float(f1_score(test[a.target], Pt.argmax(1), average="macro"))
        metrics["final_boosting_rounds"] = int(pipe.named_steps["clf"].n_iter_)
        print(f"test macro-F1 {metrics['test_macro_f1']:.4f}")

    metrics["runtime_min"] = round((time.time() - t0) / 60, 1)
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2)
    print(f"({metrics['runtime_min']} min) -> {out}")


if __name__ == "__main__":
    main()
