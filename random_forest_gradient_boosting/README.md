# Random Forest and Gradient Boosting (Md Imran Khaled)

Data preparation, Random Forest, Gradient Boosting and the shared evaluation for the
CIS 678 Team Grand Rapids project (2024 NHTSA CRSS occupant injury severity, five KABCO classes).

Start with **`CRSS_4_complete_project.ipynb`**: it loads the saved results in `results/` and walks
through every step with explanations. It trains nothing and runs in seconds.

## Contents

| Path | What |
|---|---|
| `CRSS_4_complete_project.ipynb` | Summary notebook: data, protocol, Random Forest, overfitting study, ablations, Gradient Boosting, comparison, feature importance, final held-out test results |
| `preprocess.py` | Builds the shared dataset in `preprocessed/` from the raw CRSS files |
| `preprocessed/` | Shared dataset (`crss2024_occupants.csv`), column roles (`features.json`), code labels (`data_dictionary.csv`) and usage rules (`README.md`) |
| `models/random_forest.py` | Random Forest: randomized search on the predefined folds, final model, test predictions |
| `models/gradient_boosting.py` | Histogram Gradient Boosting: randomized search, cross-validation predictions, optional test run |
| `models/evaluate.py` | Shared evaluator for any model's prediction files (format in `models/PREDICTIONS_FORMAT.md`) |
| `models/rf_*.py`, `models/gb_cv_importance.py`, `models/run_rf_experiments.sh` | Cross-validation predictions, leaf-size sweep, ablations, permutation importance |
| `models/make_complete_notebook.py` | Regenerates the summary notebook |
| `results/rf/`, `results/gb/` | Saved metrics, search results, predictions, plots and logs of every run |
| `results/comparison/` | Evaluator output: `cv_rf_gb` (cross-validation), `cv_rf_ablations`, `test_rf_gb` (held-out test) |

## Main results

| Model | CV macro-F1 | Test macro-F1 | Test ROC-AUC | Test AP | Test accuracy |
|---|---|---|---|---|---|
| Majority baseline | 0.168 | 0.168 | 0.500 | 0.200 | 0.721 |
| Random Forest | 0.422 | 0.444 | 0.854 | 0.421 | 0.693 |
| Gradient Boosting | 0.418 | 0.425 | 0.861 | 0.433 | 0.723 |

Cross-validation: 92,651 occupants, five crash-grouped folds. Test: 23,160 held-out occupants,
not used for tuning or model selection.

## Reproducing

Python 3.12 with the packages in `requirements.txt`. Run everything from this folder.
Seeds are fixed at 42. Times are for a 4-CPU server.

The raw 2024 CRSS files (`accident.csv`, `vehicle.csv`, `person.csv`) are not in this repository
because of their size. They are only needed to rebuild `preprocessed/`; download them from NHTSA
(https://www.nhtsa.gov/file-downloads?p=nhtsa/downloads/CRSS/2024/) and place them next to `preprocess.py`.

| Step | Command | Time |
|---|---|---|
| Dataset | `python preprocess.py` | minutes |
| Random Forest search and final model | `python models/random_forest.py --run main` | ~107 min |
| Random Forest CV predictions, importance | `python models/rf_cv_predictions.py --run main`; `python models/rf_cv_importance.py --run main` | ~1 h |
| Leaf-size sweep and ablations | `bash models/run_rf_experiments.sh` | a few hours |
| Gradient Boosting search and CV predictions | `python models/gradient_boosting.py --run main` | ~232 min |
| Gradient Boosting importance | `python models/gb_cv_importance.py --run main` | ~50 min |
| Cross-validation comparison | `python models/evaluate.py --pred RF=results/rf/main/cv_predictions.csv --pred GB=results/gb/main/cv_predictions.csv --add-majority --run cv_rf_gb` | ~2 min |
| Final test, Gradient Boosting | `python models/gradient_boosting.py --run final_test --params-from results/gb/main --test` | ~2 min |
| Final test, scoring both models | `python models/evaluate.py --pred RF=results/rf/main/predictions_test.csv --pred GB=results/gb/final_test/predictions_test.csv --add-majority --run test_rf_gb` | ~1 min |
