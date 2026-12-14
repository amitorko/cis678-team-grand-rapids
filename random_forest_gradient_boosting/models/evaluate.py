"""Shared evaluation for every model in the CRSS injury-severity project.

Scores any number of prediction files on the SAME rows, folds and metrics, so the models can be
compared fairly. Each model only has to write a predictions CSV in the shared format (see
models/PREDICTIONS_FORMAT.md); this script does the rest.

  python models/evaluate.py --pred RF=results/rf/main/cv_predictions.csv \
                            --pred LR=results/lr/cv_predictions.csv \
                            --add-majority --run cv_all

  python models/evaluate.py --pred RF=results/rf/main/predictions_test.csv --run test_all

Whether a file is cross-validation (out-of-fold, training rows) or held-out test is detected from
its row ids. All files in one call must be the same kind and the same target.

Metrics (all from the predictions, nothing is refitted):
  accuracy, balanced accuracy, macro-F1 (pooled and per fold), weighted F1,
  per-class precision / recall / F1,
  one-vs-rest ROC-AUC and PR-AUC (average precision) per class and macro-averaged,
  ordinal metrics: mean absolute class error and quadratic weighted kappa,
  crash-grouped bootstrap 95% CIs, and paired differences against a reference model.

Writes into results/comparison/<run>/:
  summary.csv              one row per model (headline table)
  per_class.csv            one row per model x class
  per_fold.csv             macro-F1 per CV fold (CV only)
  paired_vs_<ref>.csv      bootstrap difference of each model against the reference
  metrics.json             everything above plus confusion matrices
  confusion_<model>.png    row-normalised confusion matrix with counts
  pr_curves.png, roc_curves.png   one panel per class, all models overlaid
"""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "preprocessed"
ID_COLS = ["id_casenum", "id_veh_no", "id_per_no"]

# Fixed categorical order (validated reference palette); the majority baseline is always grey.
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#008a17", "#ee7fac", "#f2a600"]
BASELINE_GREY = "#8c8c8c"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", action="append", default=[], metavar="NAME=PATH",
                   help="a model's predictions file; repeat for each model")
    p.add_argument("--add-majority", action="store_true",
                   help="add a majority-class baseline (class priors from the training folds)")
    p.add_argument("--reference", help="model the others are compared against (default: first --pred)")
    p.add_argument("--run", default="comparison", help="output folder under results/comparison/")
    p.add_argument("--bootstrap", type=int, default=200, help="crash-grouped bootstrap resamples (0 = off)")
    p.add_argument("--seed", type=int, default=678)
    p.add_argument("--allow-partial", action="store_true",
                   help="allow files that cover only part of the split (otherwise an error)")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    if not a.pred and not a.add_majority:
        p.error("give at least one --pred")
    return a


# ---------------------------------------------------------------- loading and validation

def load_reference():
    F = json.load(open(DATA / "features.json"))
    cols = ID_COLS + [F["split_column"], F["cv_fold_column"], "target_5class", "target_4class"]
    ref = pd.read_csv(DATA / "crss2024_occupants.csv", usecols=cols)
    ref = ref.rename(columns={F["split_column"]: "split", F["cv_fold_column"]: "cv_fold"})
    return ref, F


def class_names(F, target):
    lab = F["severity_labels"]
    if target == "target_4class":
        lab = {"0": lab["0"], "1": lab["1"], "2": lab["2"], "3": "Serious or fatal (A+K)"}
    return [lab[str(k)] for k in sorted(int(k) for k in lab)]


def load_predictions(name, path, ref, allow_partial):
    df = pd.read_csv(path)
    missing = [c for c in ID_COLS + ["y_true", "y_pred"] if c not in df.columns]
    if missing:
        sys.exit(f"[{name}] {path}: missing required columns {missing} (see models/PREDICTIONS_FORMAT.md)")
    if df.duplicated(ID_COLS).any():
        sys.exit(f"[{name}] {df.duplicated(ID_COLS).sum()} duplicated occupant ids")

    m = df.merge(ref, on=ID_COLS, how="left", suffixes=("", "_ref"), indicator=True)
    if (m["_merge"] != "both").any():
        sys.exit(f"[{name}] {(m['_merge'] != 'both').sum()} rows have ids not in the shared dataset")
    splits = m["split"].unique()
    if len(splits) != 1:
        sys.exit(f"[{name}] rows mix splits {list(splits)}; CV and test predictions go in separate files")
    split = splits[0]
    kind = "cv" if split == "train" else "test"
    n_split = (ref["split"] == split).sum()
    if len(m) != n_split:
        msg = f"[{name}] covers {len(m):,} of {n_split:,} {split} rows"
        if not allow_partial:
            sys.exit(msg + " (use --allow-partial to evaluate anyway; results will not be comparable)")
        print("WARNING:", msg)

    # Which target was used? y_true must match one of them exactly.
    target = next((t for t in ("target_5class", "target_4class") if (m["y_true"] == m[t]).all()), None)
    if target is None:
        sys.exit(f"[{name}] y_true matches neither target_5class nor target_4class - rows misaligned?")
    K = 5 if target == "target_5class" else 4
    if not m["y_pred"].isin(range(K)).all():
        sys.exit(f"[{name}] y_pred has values outside 0..{K - 1}")

    if kind == "cv":
        if "cv_fold" in df.columns and not (m["cv_fold"] == m["cv_fold_ref"]).all():
            sys.exit(f"[{name}] cv_fold differs from the shared cv_fold column - use the predefined folds")
        m = m.drop(columns=[c for c in ["cv_fold_ref"] if c in m.columns])
    else:
        m = m.drop(columns=[c for c in ["cv_fold_ref"] if c in m.columns])

    pcols = [f"proba_{k}" for k in range(K)]
    P = None
    if all(c in m.columns for c in pcols):
        P = m[pcols].to_numpy(float)
        if np.isnan(P).any():
            sys.exit(f"[{name}] probability columns contain NaN")
        s = P.sum(1)
        if np.abs(s - 1).max() > 1e-3:
            sys.exit(f"[{name}] probabilities do not sum to 1 (max deviation {np.abs(s - 1).max():.3g})")
        P = P / s[:, None]
    else:
        print(f"WARNING: [{name}] no proba_0..proba_{K - 1} columns - ROC-AUC, PR-AUC and log loss skipped")

    m = m.sort_values(ID_COLS).reset_index(drop=True)
    if P is not None:
        P = m[pcols].to_numpy(float)
        P = P / P.sum(1, keepdims=True)
    return dict(name=name, path=str(path), kind=kind, target=target, K=K, df=m, P=P)


def majority_baseline(ref, kind, target, K):
    """Predicts the most frequent class; probabilities are the class priors of the data it may see."""
    split = "train" if kind == "cv" else "test"
    m = ref[ref["split"] == split].sort_values(ID_COLS).reset_index(drop=True).copy()
    train = ref[ref["split"] == "train"]
    P = np.zeros((len(m), K))
    if kind == "cv":
        for f in sorted(m["cv_fold"].unique()):
            prior = np.bincount(train.loc[train["cv_fold"] != f, target], minlength=K) / (train["cv_fold"] != f).sum()
            P[(m["cv_fold"] == f).to_numpy()] = prior
    else:
        P[:] = np.bincount(train[target], minlength=K) / len(train)
    m["y_true"] = m[target]
    m["y_pred"] = P.argmax(1)
    return dict(name="Majority", path="(built in)", kind=kind, target=target, K=K, df=m, P=P)


# ---------------------------------------------------------------- metrics

def safe(fn, *args, **kw):
    try:
        return float(fn(*args, **kw))
    except ValueError:
        return float("nan")


def headline(y, yp, P, K, w=None):
    """The metrics that get bootstrapped. w = per-row bootstrap weights (None = plain)."""
    out = {"macro_f1": f1_score(y, yp, average="macro", labels=range(K), sample_weight=w, zero_division=0)}
    if P is not None:
        Y = np.eye(K)[y]
        out["macro_roc_auc"] = np.mean([safe(roc_auc_score, Y[:, k], P[:, k], sample_weight=w) for k in range(K)])
        out["macro_pr_auc"] = np.mean([safe(average_precision_score, Y[:, k], P[:, k], sample_weight=w)
                                       for k in range(K)])
    return out


def evaluate(model, names):
    d, P, K = model["df"], model["P"], model["K"]
    y, yp = d["y_true"].to_numpy(), d["y_pred"].to_numpy()
    prec, rec, f1, sup = precision_recall_fscore_support(y, yp, labels=range(K), zero_division=0)
    res = {
        "model": model["name"], "kind": model["kind"], "target": model["target"], "n": int(len(d)),
        "accuracy": accuracy_score(y, yp),
        "balanced_accuracy": balanced_accuracy_score(y, yp),
        **headline(y, yp, P, K),
        "weighted_f1": f1_score(y, yp, average="weighted", zero_division=0),
        "mean_abs_class_error": float(np.abs(y - yp).mean()),
        "quadratic_kappa": cohen_kappa_score(y, yp, weights="quadratic"),
        "share_of_errors_off_by_one": float((np.abs(y - yp) == 1).sum() / max((y != yp).sum(), 1)),
    }
    if P is not None:
        res["log_loss"] = log_loss(y, np.clip(P, 1e-15, 1), labels=range(K))
    per_class = []
    Y = np.eye(K)[y]
    for k in range(K):
        row = {"model": model["name"], "class_id": k, "class": names[k], "support": int(sup[k]),
               "prevalence": float(sup[k] / len(y)),
               "precision": prec[k], "recall": rec[k], "f1": f1[k]}
        if P is not None:
            row["roc_auc"] = safe(roc_auc_score, Y[:, k], P[:, k])
            row["pr_auc"] = safe(average_precision_score, Y[:, k], P[:, k])
            row["pr_auc_lift"] = row["pr_auc"] / row["prevalence"]   # 1.0 = no better than chance
        per_class.append(row)
    per_fold = []
    if model["kind"] == "cv":
        for f in sorted(d["cv_fold"].unique()):
            s = (d["cv_fold"] == f).to_numpy()
            per_fold.append({"model": model["name"], "cv_fold": int(f),
                             "macro_f1": f1_score(y[s], yp[s], average="macro", labels=range(K), zero_division=0)})
        v = [r["macro_f1"] for r in per_fold]
        res["macro_f1_fold_mean"], res["macro_f1_fold_std"] = float(np.mean(v)), float(np.std(v))
    res["confusion_matrix"] = confusion_matrix(y, yp, labels=range(K)).tolist()
    return res, per_class, per_fold


def bootstrap_weights(groups, B, seed):
    """Crash-grouped bootstrap as row weights: each crash is drawn with replacement, all its occupants
    move together (occupants of one crash are not independent)."""
    rng = np.random.default_rng(seed)
    codes, n_groups = pd.factorize(groups)[0], groups.nunique()
    for _ in range(B):
        counts = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
        yield counts[codes].astype(float)


# ---------------------------------------------------------------- plots

def model_colors(models):
    colors, i = {}, 0
    for m in models:
        if m["name"] == "Majority":
            colors[m["name"]] = BASELINE_GREY
        else:
            colors[m["name"]] = SERIES[i % len(SERIES)]
            i += 1
    return colors


def plot_confusion(res, names, path):
    cm = np.array(res["confusion_matrix"])
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    short = [re.search(r"\(([^)]*)\)", n).group(1) if "(" in n else n for n in names]
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]:,})", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.55 else "#191919")
    ax.set_xticks(range(len(names)), short)
    ax.set_yticks(range(len(names)), short)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{res['model']} - recall per true class ({res['kind']})", fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_curves(models, names, colors, kind, split, path):
    # A constant-score model (the majority baseline) has no curve: it is the chance line, drawn below.
    with_p = [m for m in models if m["P"] is not None and m["name"] != "Majority"]
    if not with_p:
        return
    K = with_p[0]["K"]
    fig, axes = plt.subplots(1, K, figsize=(3.0 * K, 3.1), sharey=True)
    for k, ax in enumerate(axes):
        prev = (with_p[0]["df"]["y_true"].to_numpy() == k).mean()
        if kind == "pr":
            ax.axhline(prev, color=BASELINE_GREY, lw=1.2, ls="--", label=f"Chance ({prev:.2f})")
        for m in with_p:
            y = (m["df"]["y_true"].to_numpy() == k).astype(int)
            p = m["P"][:, k]
            if kind == "pr":
                a, b, _ = precision_recall_curve(y, p)
                x_, y_, score = b, a, average_precision_score(y, p)
            else:
                x_, y_, _ = roc_curve(y, p)
                score = roc_auc_score(y, p)
            ax.plot(x_, y_, color=colors[m["name"]], lw=2, label=f"{m['name']} ({score:.2f})")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color=BASELINE_GREY, lw=1.2, ls="--", label="Chance (0.50)", zorder=0)
        ax.set_title(names[k], fontsize=8)
        ax.set_xlabel("Recall" if kind == "pr" else "False positive rate", fontsize=8)
        ax.grid(color="#ececec", lw=0.6)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=6.5, frameon=False, loc="upper right" if kind == "pr" else "lower right")
    axes[0].set_ylabel("Precision" if kind == "pr" else "True positive rate", fontsize=8)
    fig.suptitle(("Precision-recall" if kind == "pr" else "ROC") + " curves, one-vs-rest, "
                 + ("cross-validation (out-of-fold)" if split == "cv" else "held-out test"), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    a = parse_args()
    ref, F = load_reference()
    models = []
    for spec in a.pred:
        if "=" not in spec:
            sys.exit(f"--pred expects NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        models.append(load_predictions(name, Path(path), ref, a.allow_partial))
        print(f"loaded {name}: {models[-1]['kind']}, {models[-1]['target']}, {len(models[-1]['df']):,} rows"
              + ("" if models[-1]["P"] is not None else ", labels only"))

    kinds = {m["kind"] for m in models}
    targets = {m["target"] for m in models}
    if len(kinds) > 1 or len(targets) > 1:
        sys.exit(f"all files must share split and target; got {kinds} / {targets}")
    kind = kinds.pop() if kinds else "cv"
    target = targets.pop() if targets else F["target"]
    K = 5 if target == "target_5class" else 4
    if a.add_majority:
        models.insert(0, majority_baseline(ref, kind, target, K))
    names = class_names(F, target)

    # Same rows in the same order for every model (needed for paired comparison).
    base_ids = models[0]["df"][ID_COLS]
    same_rows = all(len(m["df"]) == len(base_ids) and (m["df"][ID_COLS].values == base_ids.values).all()
                    for m in models)

    summary, per_class, per_fold, full = [], [], [], {}
    for m in models:
        r, pc, pf = evaluate(m, names)
        full[m["name"]] = r
        summary.append({k: v for k, v in r.items() if k != "confusion_matrix"})
        per_class += pc
        per_fold += pf

    # Crash-grouped bootstrap: CIs for each model, and paired differences vs the reference.
    ref_name = a.reference or next((m["name"] for m in models if m["name"] != "Majority"), models[0]["name"])
    paired = []
    if a.bootstrap and same_rows:
        groups = models[0]["df"]["id_casenum"]
        draws = {m["name"]: [] for m in models}
        for w in bootstrap_weights(groups, a.bootstrap, a.seed):
            for m in models:
                draws[m["name"]].append(headline(m["df"]["y_true"].to_numpy(), m["df"]["y_pred"].to_numpy(),
                                                 m["P"], K, w))
        for row in summary:
            D = pd.DataFrame(draws[row["model"]])
            for c in D.columns:
                row[f"{c}_ci_low"], row[f"{c}_ci_high"] = np.percentile(D[c], [2.5, 97.5])
        R = pd.DataFrame(draws[ref_name])
        for m in models:
            if m["name"] == ref_name:
                continue
            D = pd.DataFrame(draws[m["name"]])
            for c in D.columns.intersection(R.columns):
                diff = D[c] - R[c]
                point = full[m["name"]][c] - full[ref_name][c]
                paired.append({"model": m["name"], "reference": ref_name, "metric": c, "difference": point,
                               "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5),
                               "share_of_resamples_better": float((diff > 0).mean())})
    elif a.bootstrap:
        print("WARNING: models cover different rows - bootstrap CIs and paired comparison skipped")

    out = ROOT / "results" / "comparison" / a.run
    out.mkdir(parents=True, exist_ok=True)
    S = pd.DataFrame(summary)
    S.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(per_class).to_csv(out / "per_class.csv", index=False)
    if per_fold:
        pd.DataFrame(per_fold).pivot(index="cv_fold", columns="model", values="macro_f1").to_csv(out / "per_fold.csv")
    if paired:
        pd.DataFrame(paired).to_csv(out / f"paired_vs_{re.sub(r'[^A-Za-z0-9_-]', '_', ref_name)}.csv", index=False)
    json.dump({"kind": kind, "target": target, "classes": names, "bootstrap": a.bootstrap, "seed": a.seed,
               "reference": ref_name, "files": {m["name"]: m["path"] for m in models},
               "models": full, "per_class": per_class, "paired": paired},
              open(out / "metrics.json", "w"), indent=2, default=float)

    if not a.no_plots:
        colors = model_colors(models)
        for m in models:
            plot_confusion(full[m["name"]], names, out / f"confusion_{re.sub(r'[^A-Za-z0-9_-]', '_', m['name'])}.png")
        plot_curves(models, names, colors, "pr", kind, out / "pr_curves.png")
        plot_curves(models, names, colors, "roc", kind, out / "roc_curves.png")

    # Console summary
    show = ["model", "accuracy", "balanced_accuracy", "macro_f1", "macro_roc_auc", "macro_pr_auc",
            "quadratic_kappa", "mean_abs_class_error"]
    pd.set_option("display.width", 200)
    print(f"\n{kind.upper()} - {target} - {len(models[0]['df']):,} occupants")
    print(S[[c for c in show if c in S.columns]].round(4).to_string(index=False))
    pc = pd.DataFrame(per_class)
    cols = [c for c in ["recall", "f1", "roc_auc", "pr_auc", "pr_auc_lift"] if c in pc.columns]
    print("\nper class:")
    print(pc.pivot(index="class", columns="model", values=cols).reindex(names).round(3).to_string())
    if paired:
        print(f"\npaired vs {ref_name} (crash bootstrap, {a.bootstrap} resamples):")
        print(pd.DataFrame(paired).round(4).to_string(index=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
