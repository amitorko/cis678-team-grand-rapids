"""Builds CRSS_4_complete_project.ipynb: the whole of Md's part, final results, plain-language explanations.

  python models/make_complete_notebook.py CRSS_4_complete_project.ipynb

The notebook trains nothing (that takes hours on the 4-CPU server). It loads what the scripts in models/
saved under results/ and explains it. Every cell runs in seconds.
"""
import json
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "CRSS_4_complete_project.ipynb"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md(r"""
# CRSS 2024 injury severity: the complete project (Md's part)

**CIS 678 · Team Grand Rapids · Md Imran Khaled**

**The question:** for each person inside a vehicle in a crash, predict how badly they were injured, on the
police KABCO scale:

| Code | Class | Meaning |
|---|---|---|
| 0 | O | No apparent injury |
| 1 | C | Possible injury |
| 2 | B | Suspected minor injury |
| 3 | A | Suspected serious injury |
| 4 | K | Fatal |

This notebook **trains nothing** (training takes hours on this server). It loads the saved results of the
scripts in `models/` and explains each step: what was done, why, and what came out.

### Status of my tasks

| Task | Status | Section |
|---|---|---|
| Preprocessing: merged, cleaned, leak-free dataset with fixed splits | ✅ Done | 1 |
| Evaluation protocol and shared evaluation script for the team | ✅ Done | 2 |
| Random Forest: tuned | ✅ Done, CV macro-F1 0.422 | 3 |
| Random Forest overfitting study | ✅ Done | 4 |
| Random Forest ablations | ✅ Done | 5 |
| Gradient Boosting: implemented and tuned | ✅ Done, CV macro-F1 0.417 | 6 |
| Baseline vs RF vs GB comparison (macro-F1, ROC-AUC, PR-AUC, per class) | ✅ Done | 7 |
| Feature importance for RF and GB | ✅ Done | 8 |
| Final held-out test evaluation of RF and GB | ✅ Done, test macro-F1 0.444 (RF) and 0.425 (GB) | 10 |
""")

code(r"""
# Setup: run this notebook from the folder that holds models/, results/ and preprocessed/.
import sys, json
from pathlib import Path
PROJECT = Path.cwd()
venv = PROJECT / '.venv/lib/python3.12/site-packages'   # on our server the libraries live in the project's .venv
if venv.exists():
    sys.path.insert(0, str(venv))

import pandas as pd, numpy as np
from IPython.display import Image, display
pd.set_option('display.width', 180); pd.set_option('display.max_columns', 30)

R = PROJECT / 'results'
CLASSES = ['No injury (O)', 'Possible (C)', 'Minor (B)', 'Serious (A)', 'Fatal (K)']
def load(p): return json.load(open(p))
def params(series):
    p = pd.json_normalize(series.map(eval)); p.columns = [c.replace('clf__', '') for c in p.columns]; return p
print('ready')
""")

# ------------------------------------------------------------------ 1. data
md(r"""
## 1. The data I prepared

**Source:** NHTSA Crash Report Sampling System (CRSS) 2024, three files: crashes (`accident.csv`),
vehicles (`vehicle.csv`) and people (`person.csv`). Script: `preprocess.py` → `preprocessed/`.

**What I did, and why:**
1. **One row = one person inside a moving vehicle.** People were joined to their vehicle, and the vehicle to
   its crash. Injury belongs to a person: two people in one crash can end up very differently.
2. **Kept only drivers and passengers** (dropped pedestrians, cyclists, parked-car occupants): 126,159 → 120,492.
3. **Dropped people whose injury level is unknown** (the label is missing): 120,492 → **115,811**.
   No one was dropped because some *other* detail was missing.
4. **Removed "cheating" columns (data leakage):** anything that is known only *because* of the injury:
   hospital transport, injury counts and maximum severity in the crash or vehicle, NHTSA's imputed severity,
   sampling-design columns (CRSS samples crashes partly by severity), alcohol/drug *test* results (tests are
   given mostly to badly hurt people), towing, and all NHTSA-imputed `*_IM` columns.
5. **Unknown codes** (e.g. age 999) became missing values, plus a yes/no "was it missing?" column.
   For categories, "unknown" stays its own category, since *not being recorded* can carry information.
6. **No encoding, filling-in or scaling in the shared file:** each model does that inside its own pipeline,
   fitted only on training data, so nothing leaks from validation rows.
7. **Two borderline features kept but tested** (section 5): `DEFORMED` (vehicle damage) and `M_HARM`
   (most harmful event). They are known at the scene, but close to crash severity.
""")

code(r"""
df = pd.read_csv(PROJECT / 'preprocessed/crss2024_occupants.csv')
F = load(PROJECT / 'preprocessed/features.json')
n_main = len(F['categorical']) + len(F['numeric']) + len(F['binary'])
print(f'{df.shape[0]:,} occupants x {df.shape[1]} columns, from {df.id_casenum.nunique():,} crashes')
print(f"main features: {len(F['categorical'])} categorical + {len(F['numeric'])} numeric + {len(F['binary'])} yes/no = {n_main}")
print(f"optional 'other vehicle' features: {len(F['context_other_vehicles'])};  borderline: {F['borderline_features']}")

counts = df.target_5class.value_counts().sort_index()
display(pd.DataFrame({'class': CLASSES, 'occupants': counts.values,
                      'share': (counts / counts.sum()).map('{:.1%}'.format).values}))
""")

md(r"""
**Why this matters:** 72% of people are uninjured and fewer than 1% die. A "model" that always says
*no injury* is 72% accurate and finds no injured person at all. So accuracy is the wrong yardstick (section 2).
""")

# ------------------------------------------------------------------ 2. protocol
md(r"""
## 2. A fair test: splits and metrics

**Splits (fixed in the CSV, seed 42):**
- **Test set, 20%:** locked away, used once at the very end.
- **Training set, 80%:** cut into **5 folds**. A model trains on 4 folds and is graded on the 5th, five
  times over (*cross-validation*, CV). All tuning and comparisons use these CV grades only.
- **Grouped by crash:** everyone from one crash is in the same fold (and the same side of the test split).
  People in one crash share speed, weather and impact; splitting them would let a model "recognise" the
  crash and look better than it is.
- **Stratified:** every fold has the same mix of injury levels, including the rare fatal cases.
- **Every model uses the same folds**, so fold-by-fold comparisons are fair.
""")

code(r"""
tr = df[df.split == 'train']
print(f"train {len(tr):,}  /  test {(df.split == 'test').sum():,}")
display(pd.crosstab(tr.cv_fold, tr.target_5class, normalize='index').set_axis(CLASSES, axis=1)
        .map('{:.1%}'.format).rename_axis('fold'))
print('Crashes that appear in more than one fold:',
      int((tr.groupby('id_casenum').cv_fold.nunique() > 1).sum()))
""")

md(r"""
**Metrics, and why each one:**

| Metric | In plain words | Why |
|---|---|---|
| **Macro-F1** (main) | F1 for each injury level, averaged with equal weight | Fatal counts as much as "no injury" |
| **ROC-AUC** | Pick one person with a given level and one without: how often does the model rank the first higher? 0.5 = coin flip | Judges the risk scores, not one threshold |
| **PR-AUC** | How precise the model is when hunting for one class; chance = how common the class is | Honest for rare classes |
| **Per-class recall** | Share of each level the model found | Are serious and fatal cases caught? |
| **Quadratic kappa (QWK)** | Agreement that punishes far-off mistakes more | Calling a death "no injury" is worse than calling it "serious" |

**Shared evaluation script:** `models/evaluate.py` scores any model's saved predictions on the same rows,
folds and metrics. It also resamples whole crashes 200 times (*bootstrap*) to say whether a difference
between two models is real or noise. Teammates' models plug in through `models/PREDICTIONS_FORMAT.md`.
""")

# ------------------------------------------------------------------ 3. RF
md(r"""
## 3. Random Forest

**What it is:** hundreds of decision trees, each trained on a random sample of rows and features; they vote.
**Why:** handles many mixed features and their combinations (e.g. no belt *and* high speed), needs no
scaling, robust to noise. Script: `models/random_forest.py`.

**Setup:**
- Categories one-hot encoded (rare levels < 20 grouped): 88 features → 873 columns. Missing numbers → median.
- **Class weights:** a fatal case counts about 90× a no-injury case, so the forest does not ignore rare classes.
- **Tuning:** 30 random combinations of settings, each scored by mean CV macro-F1. 150 trees while
  searching, 300 in the final model.
""")

code(r"""
s = pd.read_csv(R / 'rf/main/cv_results.csv')
t = pd.concat([params(s.params), s[['mean_test_score', 'std_test_score', 'mean_train_score']]], axis=1)
print('Top 5 of the 30 settings tried:')
display(t.rename(columns={'mean_test_score': 'CV macro-F1', 'std_test_score': '± folds',
                          'mean_train_score': 'train macro-F1'}).head(5).round(3))
m = load(R / 'rf/main/metrics.json')
print('Chosen:', {k.replace('clf__', ''): v for k, v in m['best_params'].items()})
print(f"CV macro-F1 {m['cv_macro_f1_mean']:.3f} ± {m['cv_macro_f1_std']:.3f}   train {m['cv_train_macro_f1']:.3f}   "
      f"out-of-bag {m['oob_macro_f1']:.3f}")
""")

md(r"""
**How to read it:**
- The top settings all use leaf size 5 and score 0.419–0.422: the result does not hinge on one lucky setting.
- Fold scores vary by only ±0.008: stable.
- **Train 0.81 vs CV 0.42:** the forest memorises its training rows. Section 4 checks whether that hurts.
- **Out-of-bag 0.465 > CV 0.422:** out-of-bag scoring is *not* grouped by crash, so it likely gets a free
  boost from passengers of crashes it trained on. This supports grouping the folds by crash.
""")

# ------------------------------------------------------------------ 4. overfitting
md(r"""
## 4. Is the Random Forest overfitting? (leaf-size sweep)

I forced each tree leaf to hold more people (`min_samples_leaf`), which makes trees simpler and stops
memorising. Everything else was kept at the tuned values. Script: `models/rf_regularization_curve.py`.
""")

code(r"""
C = pd.read_csv(R / 'rf/regularization/curve.csv')
display(C[['min_samples_leaf', 'train_macro_f1', 'cv_macro_f1', 'gap', 'cv_macro_roc_auc', 'cv_macro_pr_auc',
           'cv_recall_0', 'cv_recall_4']]
        .rename(columns={'min_samples_leaf': 'min people per leaf', 'train_macro_f1': 'train F1',
                         'cv_macro_f1': 'CV F1', 'gap': 'train − CV', 'cv_macro_roc_auc': 'CV ROC-AUC',
                         'cv_macro_pr_auc': 'CV PR-AUC', 'cv_recall_0': 'recall no-injury',
                         'cv_recall_4': 'recall fatal'}).round(3))
display(Image(R / 'rf/regularization/curve.png'))
""")

md(r"""
**Conclusion:**
- Simpler trees close the gap (0.63 → 0.04), but the **validation score peaks at leaf size 5** (0.422) and
  falls on both sides. The tuned setting is the sweet spot; the remaining gap is the normal price of a
  flexible model, not a defect.
- **Trade-off worth reporting:** bigger leaves catch far more deaths (fatal recall 0.27 → 0.51 at leaf 20
  → 0.70 at leaf 100) at the cost of more false alarms and lower macro-F1. If the goal were "catch as many
  deaths as possible", a bigger leaf would be the right choice.
""")

# ------------------------------------------------------------------ 5. ablations
md(r"""
## 5. "What if" experiments (ablations)

Each run changes **one** thing and reuses the tuned settings, so any difference comes from that change.

| Run | Change | Question |
|---|---|---|
| `ctx` | + 8 features about the *other* vehicles (e.g. a large truck involved) | Does knowing what hit you help? |
| `no_borderline` | − `DEFORMED`, `M_HARM` | Do results depend on near-outcome features? |
| `target4` | Serious + Fatal merged | How much does the tiny fatal class hold the score down? |
""")

code(r"""
S = pd.read_csv(R / 'comparison/cv_rf_ablations/summary.csv')
display(S[['model', 'macro_f1', 'macro_roc_auc', 'macro_pr_auc', 'quadratic_kappa', 'accuracy']].round(4))
P = pd.read_csv(R / 'comparison/cv_rf_ablations/paired_vs_RF.csv')
print('Difference vs main RF (95% interval from 200 crash resamples; an interval without 0 = a real difference):')
display(P[['model', 'metric', 'difference', 'ci_low', 'ci_high']].round(4))

t4 = load(R / 'rf/target4/cv_metrics.json')
print(f"4-class target: CV macro-F1 {t4['cv_macro_f1_mean']:.3f}; merged 'Serious or fatal' F1 "
      f"{t4['cv_per_class']['Serious or fatal (A+K)']['f1-score']:.3f}")
""")

md(r"""
**Conclusions:**
- **Other-vehicle features:** no change in macro-F1, AUCs +0.001. The occupant's own vehicle damage, air bag
  and belt already describe how violent the crash was.
- **Without the borderline features:** macro-F1 unchanged, but ROC-AUC −0.011 and PR-AUC −0.009 (real).
  They help rank risk, but the model does not depend on them; the results are not driven by near-outcome data.
- **4 classes:** macro-F1 0.48; the merged "serious or fatal" class gets F1 0.46, against 0.35 and 0.29
  separately. Fatal alone (about 740 people in training) is too small to learn well. 4- and 5-class
  macro-F1 are not directly comparable (different averages).
""")

# ------------------------------------------------------------------ 6. GB
md(r"""
## 6. Gradient Boosting

**What it is:** trees built **one after another**, each fixing the previous ones' mistakes (a forest builds
them independently and averages). Usually the strongest family for table data. I used scikit-learn's
`HistGradientBoostingClassifier` (the LightGBM method). Script: `models/gradient_boosting.py`.

**Setup:**
- **Same folds, same metric, same budget** as RF (30 random settings, macro-F1): a fair comparison.
- Handles categories and missing values itself: no one-hot, no filling in (88 inputs, not 873).
- **Early stopping:** keeps adding trees until a 10% slice of the training folds stops improving.
- Class weights: fully balanced, or a milder square-root version.
""")

code(r"""
s = pd.read_csv(R / 'gb/main/cv_results.csv')
t = pd.concat([params(s.params), s[['mean_test_score', 'mean_train_score']]], axis=1)
print('Top 5 of the 30 settings tried:')
display(t.rename(columns={'mean_test_score': 'CV macro-F1', 'mean_train_score': 'train macro-F1'}).head(5).round(4))
g = load(R / 'gb/main/metrics.json')
print('Chosen:', {k.replace('clf__', ''): v for k, v in g['best_params'].items()})
print(f"CV macro-F1 {g['cv_macro_f1_mean']:.3f} ± {g['cv_macro_f1_std']:.3f}   train {g['cv_train_macro_f1']:.3f}   "
      f"trees per fold {g['boosting_rounds_per_fold']}")
print('class weights (no-injury = 1):', {CLASSES[int(k)]: round(v, 1) for k, v in g['class_weight_inv_sqrt'].items()})
""")

md(r"""
**How to read it:**
- All top settings chose the **milder class weights** (fatal counts 9.5×, not ~90× as in RF). GB therefore
  says "no injury" more often: higher accuracy, fewer rare cases caught.
- **Train 0.70 vs CV 0.42:** GB memorises far less than RF (0.81).
""")

# ------------------------------------------------------------------ 7. comparison
md(r"""
## 7. Baseline vs Random Forest vs Gradient Boosting

All cross-validation, same 92,651 training people, scored by `models/evaluate.py`
(saved in `results/comparison/cv_rf_gb/`). "Majority" always says *no injury*.
""")

code(r"""
S = pd.read_csv(R / 'comparison/cv_rf_gb/summary.csv')
display(S[['model', 'accuracy', 'balanced_accuracy', 'macro_f1', 'macro_roc_auc', 'macro_pr_auc', 'quadratic_kappa']]
        .rename(columns={'balanced_accuracy': 'balanced acc.', 'macro_f1': 'macro-F1', 'macro_roc_auc': 'ROC-AUC',
                         'macro_pr_auc': 'PR-AUC', 'quadratic_kappa': 'QWK'}).round(3))
P = pd.read_csv(R / 'comparison/cv_rf_gb/paired_vs_RF.csv')
print('Difference vs RF (95% interval, 200 crash resamples):')
display(P[['model', 'metric', 'difference', 'ci_low', 'ci_high', 'share_of_resamples_better']].round(4))
""")

md(r"""
**Reading the result:**
- Both models beat the baseline by a wide margin (macro-F1 0.42 vs 0.17; ROC-AUC 0.85 vs 0.50).
- **Macro-F1: a tie** (GB − RF = −0.004, interval includes 0).
- **ROC-AUC and PR-AUC: GB slightly but really better** (better in all 200 resamples): its risk scores rank people better.
- **Accuracy is higher for GB** because its milder weights favour "no injury"; RF's balanced accuracy is higher.
""")

code(r"""
pc = pd.read_csv(R / 'comparison/cv_rf_gb/per_class.csv')
pc = pc[pc.model != 'Majority']
display(pc.pivot(index='class', columns='model', values=['recall', 'f1', 'roc_auc', 'pr_auc_lift'])
        .reindex(pc['class'].unique()).round(3))
""")

md(r"""
**Per class:**
- **RF catches more severe cases:** fatal recall 0.27 vs 0.19, serious 0.41 vs 0.39.
- **"PR-AUC lift"** = PR-AUC ÷ chance. For fatal it is ~33: both models rank people who died about 33×
  better than random.
- **Possible injury (C) is the hardest class** (ROC-AUC ~0.72–0.74).
""")

code(r"""
display(Image(R / 'comparison/cv_rf_gb/confusion_RF.png', width=430))
display(Image(R / 'comparison/cv_rf_gb/confusion_GB.png', width=430))
""")

md(r"""
**How to read a confusion matrix:** rows = true level, columns = predicted, each row sums to 1, the
diagonal is "right".
- **Most mistakes are one step off** (~66% of errors): the models understand the order of severity.
- **Fatal is mostly predicted as "serious"** (54–56%), almost never as "no injury". The model sees a
  terrible crash but cannot tell survival from death; that depends on things not in the data (medical
  response, health).
- **"Possible injury" is often called "no injury"** (41% RF, 53% GB). "Possible" is an officer's judgment
  of complained pain with no visible injury, so it is fuzzy by nature.
""")

code(r"""
display(Image(R / 'comparison/cv_rf_gb/roc_curves.png'))
display(Image(R / 'comparison/cv_rf_gb/pr_curves.png'))
""")

md(r"""
**ROC / PR curves:** one panel per class; the further a model's line is from the dashed "chance" line,
the better. RF and GB lie almost on top of each other; both are far from the baseline.

**Which model is better?** It depends on the goal: **RF** to catch more severe injuries, **GB** for
better-ranked risk scores and less memorising. On the main metric they tie in cross-validation
(section 10 shows the held-out test set).
""")

# ------------------------------------------------------------------ 8. importance
md(r"""
## 8. What drives the predictions?

**Permutation importance:** on each validation fold, shuffle one feature and measure how much macro-F1
drops. A big drop means the model relies on it. Averaged over 5 folds × 5 shuffles, never on the test set.
Chosen over the built-in tree importance, which is biased toward features with many categories.
Scripts: `models/rf_cv_importance.py`, `models/gb_cv_importance.py`.
""")

code(r"""
gi = pd.read_csv(R / 'gb/main/cv_permutation_importance.csv').reset_index(drop=True)
ri = pd.read_csv(R / 'rf/main/cv_permutation_importance.csv').reset_index(drop=True)
gi['GB rank'] = gi.index + 1; ri['RF rank'] = ri.index + 1
both = gi[['feature', 'importance_mean', 'GB rank']].merge(ri[['feature', 'importance_mean', 'RF rank']], on='feature',
                                                           suffixes=(' GB', ' RF'))
display(both.head(12).rename(columns={'importance_mean GB': 'F1 drop GB', 'importance_mean RF': 'F1 drop RF'}).round(4))
print('shared features in the top 10:', len(set(gi.feature[:10]) & set(ri.feature[:10])),
      '  rank correlation (all 88):', round(both['GB rank'].corr(both['RF rank'], method='spearman'), 2))
display(Image(R / 'rf/main/cv_permutation_importance.png', width=560))
display(Image(R / 'gb/main/cv_permutation_importance.png', width=560))
""")

md(r"""
**Talking points:**
- Both models agree on the top: **vehicle damage (DEFORMED)** and **air bag deployment (AIR_BAG)**, then
  **seat belt use (REST_USE)**, **alcohol (DRINKING)**, **ejection (EJECTION)**, age. These match road-safety
  knowledge: the models learned real patterns.
- **Crash type (ACC_TYPE)** is 3rd for GB but 30th for RF: GB splits its many categories directly, while RF
  sees them as many weak one-hot columns.
- Importance shows what the model *uses*, not what *causes* injury, and correlated features share the credit.
""")

# ------------------------------------------------------------------ 9-12
md(r"""
## 9. Limitations

- One year (2024) of police-reported data; injury levels are judged at the scene ("possible injury" is subjective).
- CRSS is a weighted sample; models were trained unweighted, so results describe the sample, not national totals.
- The fatal class is tiny (~930 people overall).
- Feature importance is association, not cause.
- One random seed per model; decision thresholds were not tuned.

## 10. Final held-out test results

The test set (23,160 people, 20% of the crashes) was locked away during all the tuning and choices above.
At the end, each model was fitted **once** on all 92,651 training people with the settings chosen by
cross-validation and scored on the test set by `models/evaluate.py` (saved in
`results/comparison/test_rf_gb/`). Gradient Boosting's test run is in `results/gb/final_test/`;
the Random Forest's test predictions come from its main run.
""")

code(r"""
T = pd.read_csv(R / 'comparison/test_rf_gb/summary.csv').set_index('model')
C = pd.read_csv(R / 'comparison/cv_rf_gb/summary.csv').set_index('model')
names = {'accuracy': 'accuracy', 'macro_f1': 'macro-F1', 'macro_roc_auc': 'ROC-AUC', 'macro_pr_auc': 'PR-AUC',
         'quadratic_kappa': 'QWK'}
both = pd.concat({(names[c], part): frame[c] for c in names for part, frame in (('CV', C), ('Test', T))}, axis=1)
display(both.loc[['Majority', 'RF', 'GB']].round(3))
PT = pd.read_csv(R / 'comparison/test_rf_gb/paired_vs_RF.csv')
print('Test set: Gradient Boosting minus Random Forest (95% interval, 200 crash resamples):')
display(PT[PT.model == 'GB'][['metric', 'difference', 'ci_low', 'ci_high', 'share_of_resamples_better']].round(4))
""")

md(r"""
**Reading the result:**
- **The test set agrees with cross-validation.** Both models score slightly higher on test than in
  cross-validation on every metric (macro-F1: RF 0.444 vs 0.422, GB 0.425 vs 0.418), so the
  cross-validation numbers were not too optimistic.
- **GB still ranks people better:** ROC-AUC +0.0066 and PR-AUC +0.0125, both intervals exclude 0.
- **RF has the higher macro-F1 on test** (GB − RF = −0.019, interval [−0.034, −0.005]). In cross-validation
  this was a tie. The gap comes almost entirely from the fatal class (next table), which has only 184
  test people, so it should be read with caution.
""")

code(r"""
pt = pd.read_csv(R / 'comparison/test_rf_gb/per_class.csv'); pt = pt[pt.model != 'Majority']
pcv = pd.read_csv(R / 'comparison/cv_rf_gb/per_class.csv'); pcv = pcv[pcv.model != 'Majority']
rec = pd.concat({'CV recall': pcv.pivot(index='class', columns='model', values='recall')[['RF', 'GB']],
                 'Test recall': pt.pivot(index='class', columns='model', values='recall')[['RF', 'GB']]}, axis=1)
rec = rec.reindex(pt['class'].unique()).round(3)
rec[('Test cases', '')] = pt[pt.model == 'RF'].set_index('class')['support'].astype(int)
display(rec)
display(Image(R / 'comparison/test_rf_gb/confusion_RF.png', width=430))
display(Image(R / 'comparison/test_rf_gb/confusion_GB.png', width=430))
""")

md(r"""
**Per class on the test set:** the same picture as in cross-validation. RF finds more of every injured
class (fatal 35.3% vs 20.7%, serious 44.4% vs 39.5%), GB is better on "no injury" and so has the higher
accuracy (72.3% vs 69.3%). Most mistakes are still one severity level off.

**Final answer to "which model is better?"** RF for catching severe injuries and for macro-F1; GB for
better-ranked risk scores. Both are far above the baseline.
""")

md(r"""
## 11. References for my part

1. L. Breiman, "Random forests," *Machine Learning*, 45(1):5–32, 2001. https://doi.org/10.1023/A:1010933404324
2. J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *Ann. Statist.*, 29(5):1189–1232, 2001. https://doi.org/10.1214/aos/1013203451
3. G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," NeurIPS 30, pp. 3146–3154, 2017. https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf
4. C. Strobl et al., "Bias in random forest variable importance measures," *BMC Bioinformatics*, 8:25, 2007. https://doi.org/10.1186/1471-2105-8-25
5. T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot ... imbalanced datasets," *PLoS ONE*, 10(3):e0118432, 2015. https://doi.org/10.1371/journal.pone.0118432
6. S. Kaufman et al., "Leakage in data mining: Formulation, detection, and avoidance," *ACM TKDD*, 6(4):1–21, 2012. https://doi.org/10.1145/2382577.2382579
7. N. V. Chawla et al., "SMOTE: Synthetic minority over-sampling technique," *JAIR*, 16:321–357, 2002. https://doi.org/10.1613/jair.953
8. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, 12:2825–2830, 2011. https://jmlr.org/papers/v12/pedregosa11a.html
9. NHTSA, *Crash Report Sampling System Analytical User's Manual, 2016–2024*, DOT HS 813 796. https://crashstats.nhtsa.dot.gov/Api/Public/ViewPublication/813796
10. A. Iranitalab and A. Khattak, "Comparison of four statistical and machine learning methods for crash severity prediction," *Accid. Anal. Prev.*, 108:27–36, 2017 (closest prior study).
11. J. Zhang et al., "Comparing prediction performance for crash injury severity among various machine learning and statistical methods," *IEEE Access*, 6:60079–60087, 2018. https://doi.org/10.1109/ACCESS.2018.2874979

## 12. Reproducing everything

From the project folder, with `.venv/bin/python` (Python 3.12, scikit-learn 1.9.1), seeds fixed at 42:

| Step | Command | Time (4 CPUs) |
|---|---|---|
| Dataset | `python preprocess.py` | minutes |
| RF search + final model | `python models/random_forest.py --run main` | ~107 min |
| RF CV predictions, importance | `python models/rf_cv_predictions.py --run main`; `python models/rf_cv_importance.py --run main` | ~1 h |
| Leaf sweep + ablations | `PY=.venv/bin/python bash models/run_rf_experiments.sh` | a few hours |
| GB search + CV predictions | `python models/gradient_boosting.py --run main` | ~232 min |
| GB importance | `python models/gb_cv_importance.py --run main` | ~50 min |
| Comparison | `python models/evaluate.py --pred RF=results/rf/main/cv_predictions.csv --pred GB=results/gb/main/cv_predictions.csv --add-majority --run cv_rf_gb` | ~2 min |
| Final test: Gradient Boosting | `python models/gradient_boosting.py --run final_test --params-from results/gb/main --test` | ~2 min |
| Final test: scoring both models | `python models/evaluate.py --pred RF=results/rf/main/predictions_test.csv --pred GB=results/gb/final_test/predictions_test.csv --add-majority --run test_rf_gb` | ~1 min |
| This notebook | `python models/make_complete_notebook.py CRSS_4_complete_project.ipynb` | seconds |
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3 (ipykernel)",
                                                  "language": "python"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i}"
json.dump(nb, open(OUT, "w"), indent=1)
print("wrote", OUT)
