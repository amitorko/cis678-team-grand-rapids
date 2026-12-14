# Shared predictions format (for `models/evaluate.py`)

Every model saves **two CSV files**. `models/evaluate.py` then scores all models on the same rows, folds and metrics
(macro-F1, per-class recall, one-vs-rest ROC-AUC and PR-AUC, confusion matrices, crash-grouped bootstrap CIs).

| File | Rows | How the predictions are made |
|---|---|---|
| `cv_predictions.csv` | all 92,651 `split == "train"` rows | **out-of-fold**: each row predicted by the model trained on the other 4 folds of the shared `cv_fold` column |
| `predictions_test.csv` | all 23,160 `split == "test"` rows | model trained on all training rows; **run once, at the end** |

## Columns

| Column | Meaning |
|---|---|
| `id_casenum`, `id_veh_no`, `id_per_no` | copied unchanged from the dataset (identify the occupant) |
| `cv_fold` | (CV file only, optional) copied from the dataset; checked against the shared folds |
| `y_true` | the target you trained on (`target_5class`, or `target_4class`) |
| `y_pred` | predicted class, 0..4 |
| `proba_0` … `proba_4` | predicted probability of each class (`predict_proba`), rows sum to 1 |

The probability columns are what ROC-AUC and PR-AUC need. Without them the file still loads, but those metrics are skipped.

## Example (any scikit-learn pipeline)

```python
import json
import pandas as pd
from sklearn.model_selection import PredefinedSplit, cross_val_predict

df = pd.read_csv("preprocessed/crss2024_occupants.csv")
F = json.load(open("preprocessed/features.json"))
features = F["categorical"] + F["numeric"] + F["binary"]
target = "target_5class"
ids = ["id_casenum", "id_veh_no", "id_per_no"]

train = df[df["split"] == "train"].reset_index(drop=True)
test = df[df["split"] == "test"].reset_index(drop=True)

pipe = ...  # your pipeline: preprocessing + model, with your tuned hyperparameters

# 1) out-of-fold predictions on the shared folds (do NOT use KFold/StratifiedKFold here)
proba = cross_val_predict(pipe, train[features], train[target],
                          cv=PredefinedSplit(train["cv_fold"]), method="predict_proba")
out = train[ids + ["cv_fold"]].copy()
out["y_true"], out["y_pred"] = train[target], proba.argmax(1)
for k in range(proba.shape[1]):
    out[f"proba_{k}"] = proba[:, k]
out.to_csv("results/<model>/cv_predictions.csv", index=False)

# 2) at the end only: fit on all training rows, predict the test set
pipe.fit(train[features], train[target])
proba = pipe.predict_proba(test[features])
out = test[ids].copy()
out["y_true"], out["y_pred"] = test[target], proba.argmax(1)
for k in range(proba.shape[1]):
    out[f"proba_{k}"] = proba[:, k]
out.to_csv("results/<model>/predictions_test.csv", index=False)
```

`proba.argmax(1)` equals the class index only because the target labels are 0..4. If you change the decision rule
(e.g. thresholds), write your own `y_pred`, but keep the raw probabilities in `proba_k`.

## Running the comparison

```bash
python models/evaluate.py --add-majority --run cv_all \
    --pred RF=results/rf/main/cv_predictions.csv \
    --pred LR=results/lr/cv_predictions.csv \
    --pred DT=results/dt/cv_predictions.csv
```

`--add-majority` builds the majority-class baseline itself. `--reference LR` changes the model the paired bootstrap
differences are measured against (default: the first `--pred`). Outputs go to `results/comparison/<run>/`.

The script refuses files that use different folds, cover only part of a split, or mix CV and test rows,
so that every number in the comparison table is computed the same way.
