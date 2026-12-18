# xai_uncertainty/ — explainability, uncertainty and a TabPFN baseline on UCI Adult

Standalone, installable module (not part of the Streamlit app). Same dataset, same features (sex **not** an input)
and the same seeded 70/30 splits as [`fairness_ab/`](../fairness_ab/README.md). Everything runs on a laptop CPU with
free/open-source libraries (SHAP, LIME, Captum, PyTorch, scikit-learn, TabPFN v2).

```bash
bash fairness_ab/download.sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e "xai_uncertainty[test,plots,tabpfn]"
python -m xai_uncertainty.run --part xai            # -> results/xai.json, figures/importance_by_method.png ...
python -m xai_uncertainty.run --part uncertainty    # -> results/uncertainty.json, figures/reliability_diagram.png
python -m xai_uncertainty.run --part tabpfn         # -> results/tabpfn.json, figures/tabpfn_reliability.png
python -m pytest xai_uncertainty/tests              # 20 tests; the Adult one skips without the CSV, the TabPFN one without tabpfn
```

Every number below is copied from the `results/*.json` files written by those commands.

**Models.** `GBM` = `HistGradientBoostingClassifier` with default settings (the "B" arm of `fairness_ab`'s offline
A/B test). `MLP` = PyTorch `105 → 128 → 64 → 1`, ReLU, dropout 0.2, Adam, early stopping on a held-out slice.
The repo's existing PyTorch model (`ml/`) is a California Housing *regressor*, so a new MLP was trained for Adult.

**Splits.** `split(df, seed)` → train / test (14,652 rows). Train → fit (75%) / holdout (25%) with `seed + 1000` as in
`fairness_ab.audit`; holdout halved into an early-stopping set and a conformal calibration set. Encoders are fitted on
the fit rows only.

## 1. Explainability (split 0, `results/xai.json`)

Test accuracy: GBM 0.870, MLP 0.858. Attributions are computed for the same 200 random test rows and summed to the
13 original features (one-hot columns added up; this keeps SHAP's additivity and IG's completeness).

| Method | Model | Output explained | Top 5 features (mean \|attribution\|) |
|---|---|---|---|
| Tree SHAP (exact) | GBM | log-odds | marital_status, age, capital_gain, education_num, occupation |
| Kernel SHAP (500 samples, 50 background rows) | GBM | log-odds | marital_status, age, education_num, capital_gain, occupation |
| LIME (1,000 samples) | GBM | P(>50K) | capital_gain, capital_loss, marital_status, education_num, hours_per_week |
| Kernel SHAP | MLP | logit | marital_status, age, relationship, occupation, education_num |
| LIME | MLP | P(>50K) | capital_gain, capital_loss, marital_status, hours_per_week, education_num |
| Integrated Gradients (Captum, 64 steps, mean baseline) | MLP | logit | marital_status, age, relationship, occupation, education_num |

Sanity checks: Tree SHAP additivity error 2.5e-14; IG max completeness (convergence) delta 0.011 logits.

**Do the methods agree?** Spearman rank correlation of the 13 global importances, and top-3 overlap:

| Pair | Spearman | top-3 overlap | per-row top-3 Jaccard |
|---|---|---|---|
| GBM Tree SHAP vs GBM Kernel SHAP | 0.98 | 2/3 | 0.84 |
| MLP Kernel SHAP vs MLP Integrated Gradients | 0.98 | 3/3 | 0.72 |
| GBM Tree SHAP vs MLP Kernel SHAP (different models) | 0.79 | 2/3 | 0.56 |
| GBM LIME vs MLP LIME | 0.90 | 3/3 | 0.76 |
| GBM Tree SHAP vs GBM LIME (same model) | 0.58 | 2/3 | 0.26 |
| MLP Kernel SHAP vs MLP LIME (same model) | 0.55 | 1/3 | 0.21 |

![importance](figures/importance_by_method.png) ![agreement](figures/method_agreement.png)

What this shows:
- **SHAP and IG agree with each other**, on both models (ρ = 0.98), and the two models broadly agree
  (ρ ≈ 0.75-0.79): marital status and age lead.
- **LIME is the outlier.** On the *same* model it ranks capital gain/loss first (75% of GBM-LIME's total weight is
  on capital_gain), and at the row level shares only ~1 of its top-3 features with SHAP. LIME agrees with *LIME on
  the other model* (ρ = 0.90) better than with SHAP on the same model, so the disagreement comes from the method
  (its quartile discretisation and local linear surrogate; capital gain is 0 for ~92% of rows, so any non-zero
  value is a large jump), not from the models. A ranking from one explainer should not be reported as "the" reason.

## 2. Connection to the bias audit: do sensitive features drive predictions?

`fairness_ab` found that dropping sex is not enough: the baseline model still selects women 17 points less often.
It did not say which features carry the gap. Here (GBM, full test set):

- **Proxy strength** (AUROC of one feature alone for predicting sex; 0.5 = no information):
  relationship 0.86, marital_status 0.75, occupation 0.75, hours_per_week 0.65; race 0.54.
- **Where the female − male gap in the model's output comes from.** The GBM's mean log-odds are 1.81 lower for
  women. Because Tree SHAP is additive, this gap splits exactly by feature: **marital_status −1.12 (62%)**,
  age −0.25, hours_per_week −0.19, capital_gain −0.16, everything else ≤ 0.03 each (relationship −0.02).
  So the sex gap in the model's output is carried mostly by marital status, a strong sex proxy (61% of men vs 15%
  of women in this sample are "Married-civ-spouse"). This describes the model, not a cause in the world.
- **Share of total attribution** on the sensitive/proxy features: marital_status 32% (GBM Tree SHAP) / 19% (MLP
  Kernel SHAP), relationship 3% / 13%, race 1.5% / 1.5%. The two models put the sex signal on *different* proxies
  (GBM: marital status; MLP: split between marital status and relationship), which a single explanation would hide.
- **Race (the sensitive attribute that is an input):** low attribution under every method (1-2%). Counterfactual
  check: setting race to "White" for the 2,131 non-white test rows changes P(>50K) by 0.023 (GBM) / 0.021 (MLP) on
  average and flips 2.0% / 2.1% of their decisions. Small, but not zero: the model does use race directly.

![gap](figures/sex_gap_decomposition.png)

## 3. Uncertainty (splits 0, 1, 2; mean ± std over splits; `results/uncertainty.json`)

Deep ensemble = 5 MLPs with different seeds. MC dropout = the first MLP with dropout on at test time, 50 passes.
ECE: 15 equal-width bins on predicted-class confidence. Conformal: split conformal, score 1 − p(true class),
calibrated on the calibration slice (4,273 rows on split 0), target coverage 90%.

| Model | Accuracy | ECE | NLL | Brier | Error-detection AUROC (entropy) | Conformal coverage @90% | Mean set size |
|---|---|---|---|---|---|---|---|
| GBM | 0.871 ± 0.001 | 0.0085 ± 0.0026 | 0.282 | 0.0895 | 0.856 | 0.903 ± 0.003 | 1.07 |
| MLP (single) | 0.857 ± 0.002 | 0.0095 ± 0.0027 | 0.310 | 0.0995 | 0.838 | 0.903 ± 0.004 | 1.11 |
| Deep ensemble (5) | 0.856 ± 0.002 | 0.0095 ± 0.0014 | 0.309 | 0.0993 | 0.840 | 0.904 ± 0.005 | 1.11 |
| MC dropout (T=50) | 0.856 ± 0.003 | 0.0088 ± 0.0013 | 0.310 | 0.0995 | 0.839 | 0.903 ± 0.004 | 1.11 |

![reliability](figures/reliability_diagram.png)

What this shows:
- **Everything is already well calibrated** (ECE < 0.01). The ensemble and MC dropout do **not** measurably improve
  accuracy, NLL or calibration over a single MLP here: differences are within split-to-split noise. On this
  easy, low-dimensional tabular task a single early-stopped MLP is not over-confident, so there is little to fix.
- **Uncertainty is higher on misclassified rows**, for every model. Mean predictive entropy on wrong rows is
  0.57 nats vs 0.24-0.27 on correct rows, and entropy separates errors from correct predictions with AUROC
  0.84-0.86. The epistemic part alone (mutual information between members/passes) is a weaker error signal:
  AUROC 0.76 (ensemble) and 0.72 (MC dropout). Most errors here are aleatoric (borderline cases), not model
  disagreement.
- **Conformal prediction hits its target**: 90.3-90.4% coverage at α = 0.1, no empty sets, and 7-11% of rows get
  the "don't know" set {≤50K, >50K}. That set is 4-5x more frequent on rows the model gets wrong (25-33%) than on
  rows it gets right (4-7%).
- **Fairness link: coverage is not equal across groups.** Marginal coverage is 90%, but it is 88.0-88.2% for men
  and 94.8-94.9% for women, for every model. Split conformal guarantees coverage on average, not per group;
  group-conditional (Mondrian) calibration would be needed to equalise it. Not done here.

## 4. Tabular foundation model: TabPFN v2 (`results/tabpfn.json`)

TabPFN v2 is a pretrained transformer that classifies by in-context learning, with no gradient training on this
data. On CPU it is limited to a context of **3,000 training rows** and was scored on a fixed random **4,000-row
subsample of the split-0 test set** (it took 745 s for those 4,000 predictions on a laptop CPU). Every model below is
scored on the same 4,000 rows. TabPFN gets the 13 label-encoded features with the 7 categoricals marked; GBM and the
MLP get the one-hot features. The newer TabPFN checkpoints (v2.5+) need a browser login and license acceptance to
download, so the ungated v2 checkpoint is pinned (`tabpfn_baseline.py`).

| Model | Training rows | Accuracy | AUROC | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| TabPFN v2 | 3,000 | 0.849 | 0.908 | **0.324** | **0.103** | **0.027** |
| GBM | 3,000 | 0.847 | 0.904 | 0.349 | 0.106 | 0.048 |
| MLP | 3,000 | 0.853 | 0.902 | 0.333 | 0.106 | 0.029 |
| GBM | 25,643 (full fit split) | **0.868** | **0.923** | 0.292 | 0.093 | 0.015 |
| MLP | 25,643 (full fit split) | 0.856 | 0.910 | 0.317 | 0.101 | 0.015 |

![tabpfn](figures/tabpfn_reliability.png)

What this shows:
- **With the same 3,000 rows, TabPFN matches GBM and the MLP on accuracy** (all within 0.6 points; the binomial
  standard error on 4,000 rows is about 0.6 points, so these are not distinguishable) and has the **best
  probabilities**: lowest NLL and Brier, and ECE 0.027 vs 0.048 for GBM trained on the same rows.
- **It does not beat the standard models trained on all the data.** GBM on the full 25,643-row fit split is 1.9
  points more accurate, with better AUROC, NLL and ECE. On CPU, TabPFN's context limit is the binding constraint, and it
  is also far slower at prediction time than GBM.

## Known limitations
- Single dataset and a single sensitive attribute (sex, recorded as binary in a 1994 census sample), as in
  `fairness_ab`. No intersectional analysis.
- Explanations cover 200 test rows from one split (Tree SHAP gap decomposition uses the full test set of split 0);
  agreement numbers were not repeated over splits or explanation seeds. Kernel SHAP uses 50 background rows and 500
  coalition samples, LIME 1,000 samples: both are approximations whose variance was not measured.
- Kernel SHAP and LIME perturb the 13 label-encoded features (so perturbed rows are valid category combinations);
  IG and Tree SHAP act on the 105 one-hot columns and are then summed. These are different notions of "a feature
  is missing", which is part of why methods disagree.
- IG uses the training mean as its baseline; a different baseline would give different attributions.
- MC dropout and ensemble hyper-parameters (dropout 0.2, 5 members, 50 passes) were set once, not tuned.
- The NLL/Brier columns show split means only; their std over splits is in the JSON (all < 0.003).
- TabPFN: one split, one 4,000-row test subsample, 3,000 context rows, no repeat over seeds, so no error bars;
  the GPU setting (larger contexts) was not tested. ECE on 4,000 rows is noisier than the full-test numbers in
  section 3.
- Proxy analysis is correlational; it shows which features carry the sex signal, not that removing them would be
  fair or desirable.
