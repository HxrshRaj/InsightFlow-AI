# fraud_risk/: card fraud, fraud graphs, credit scoring and drift

Standalone module (not part of the Streamlit app). Public data, laptop CPU, no API keys. Every number below is copied from
`results/*.json`, written by the commands here. Fairness code is reused from [`fairness_ab/`](../fairness_ab/README.md).

```bash
pip install -r fraud_risk/requirements.txt
bash fraud_risk/download.sh                 # ~300 MB into fraud_risk/data/ (git-ignored), no account needed
python -m fraud_risk.fraud                  # ~3 min   -> results/fraud.json
python -m fraud_risk.graph                  # 40 min on a busy laptop  -> results/graph.json
python -m fraud_risk.credit                 # seconds  -> results/credit.json
python -m pytest fraud_risk/tests -q        # 28 tests
```

## 1. Card fraud (ULB, September 2013, two days of European card payments)

283,726 payments after removing exact duplicates. **Split by time, not at random:** train = first 170,235 rows (342
frauds), validation = next 56,745 (57), test = last 56,746 (74). Fraud is about 0.17% of rows, so PR-AUC is the headline and
ROC-AUC is shown only to make the point that it hides the differences. Calibration and thresholds use validation only.

Mean ± std over 5 seeds (logistic regression without sampling is deterministic, so it has one run). The interval is a bootstrap over
test rows for seed 0. Cost is in euros over the test period.

| Model and imbalance strategy | PR-AUC | 95% bootstrap | ROC-AUC | Recall at 0.1% FPR | Cost at validation threshold | ECE raw → Platt |
|---|---|---|---|---|---|---|
| logreg_none | 0.695 | [0.60, 0.78] | 0.971 | 0.784 | 4029 | 0.0007 → 0.0004 |
| logreg_class_weight | 0.744 | [0.62, 0.85] | 0.982 | 0.797 | 4005 | 0.0747 → 0.0003 |
| logreg_undersample | 0.676 ± 0.073 | [0.56, 0.77] | 0.982 ± 0.003 | 0.754 ± 0.029 | 4777 ± 880 | 0.0081 → 0.0004 |
| gbm_none | 0.799 ± 0.006 | [0.72, 0.88] | 0.979 ± 0.002 | 0.800 ± 0.011 | 3433 ± 275 | 0.0004 → 0.0002 |
| gbm_class_weight | 0.369 ± 0.080 | [0.37, 0.62] | 0.778 ± 0.053 | 0.659 ± 0.047 | 4954 ± 1017 | 0.0022 → 0.0004 |
| gbm_undersample | 0.787 ± 0.013 | [0.70, 0.86] | 0.984 ± 0.002 | 0.797 ± 0.000 | 3445 ± 240 | 0.0017 → 0.0003 |
| gbm_focal | 0.787 ± 0.011 | [0.69, 0.85] | 0.979 ± 0.003 | 0.797 ± 0.000 | 3665 ± 200 | 0.0108 → 0.0002 |

Blocking nothing costs 8,838.

- **Doing nothing about imbalance was as good as anything.** Plain gradient boosting, 20:1 undersampling and focal loss are within
  noise of each other (74 test frauds give intervals about 0.15 wide). Weighting frauds by the full ~500:1 ratio **broke** LightGBM
  (0.37) under the same regularisation, while the same weighting helped logistic regression.
- **ROC-AUC hides this.** Logistic regression has a ROC-AUC of 0.971 and gradient boosting 0.979, yet PR-AUC is 0.69 vs 0.80.
- **Focal loss needed care.** A first version with a weaker leaf-hessian floor and L2 diverged (raw scores near ±2 million). It was
  diagnosed on validation data and fixed; a test now guards against it.

### Cost-based threshold

A missed fraud costs the amount plus a 15 euro fee. Blocking a good customer costs 5 euros plus 2% of the amount. **These are assumptions,
not business data.** Below, the fixed part of the blocking cost is varied for `gbm_undersample` (picked by validation PR-AUC), seed 0.
"Best possible" is the cost if the threshold could have been picked on test.

| Fixed cost of a wrong block | Threshold | Recall | Precision | Test cost | Best possible |
|---|---|---|---|---|---|
| 1.0 | 0.346 | 0.743 | 0.873 | 3467 | 3264 |
| 5.0 | 0.346 | 0.743 | 0.873 | 3499 | 3368 |
| 20.0 | 0.400 | 0.730 | 0.885 | 3633 | 3578 |
| 50.0 | 0.534 | 0.689 | 0.895 | 4844 | 3788 |

The threshold carries over well while blocking is cheap, and poorly at 50 euros (28% above the best possible), because validation has
only 57 frauds to choose from. A per-payment rule that compares expected loss with blocking cost (`expected_cost_rule`) was **not** better on
average for the selected model (3,651 vs 3,445).

### Calibration and reason codes

![reliability](figures/fraud_reliability.png) ![pr curve](figures/fraud_pr_curve.png)

Platt scaling fixes the over-confidence caused by undersampling. ECE looks tiny for every model because almost all scores are near zero, so
the diagram is more informative than the number; its middle bins hold 2 to 12 payments each and are noisy.

Each of the 63 flagged payments gets its top three SHAP drivers (exact TreeSHAP; contributions add up to the score within 3e-14).
V14, V4, V10 and V12 dominate. These are anonymised principal components, so the codes show the mechanism, not a reason a customer could
be given.

## 2. Does the graph help? (Elliptic Bitcoin)

203,769 transactions, 234,355 payment flows, 49 time steps. Train = steps 1-29, validation = 30-34, test = 35-49 (the split of Weber et
al. 2019, with validation cut from training). Three seeds, 150 epochs, best epoch and F1 threshold picked on validation. "local" = 93 features of
the transaction itself; "agg" = 72 neighbour averages supplied with the dataset.

| Model | Illicit F1 | PR-AUC | F1, steps 35-42 | F1, steps 43-49 |
|---|---|---|---|---|
| gbm_local | 0.724 ± 0.005 | 0.767 ± 0.001 | 0.826 | 0.033 |
| gbm_local+agg | 0.769 ± 0.009 | 0.791 ± 0.003 | 0.876 | 0.026 |
| mlp_local | 0.764 ± 0.019 | 0.713 ± 0.017 | 0.861 | 0.027 |
| gcn_local | 0.393 ± 0.033 | 0.438 ± 0.023 | 0.482 | 0.004 |
| sage_local | 0.680 ± 0.025 | 0.694 ± 0.023 | 0.786 | 0.026 |
| mlp_local+agg | 0.528 ± 0.023 | 0.370 ± 0.036 | 0.595 | 0.023 |
| gcn_local+agg | 0.571 ± 0.034 | 0.579 ± 0.022 | 0.646 | 0.006 |
| sage_local+agg | 0.572 ± 0.012 | 0.588 ± 0.042 | 0.650 | 0.016 |
| sage_local_shuffled_edges | 0.662 ± 0.057 | 0.598 ± 0.051 | 0.785 | 0.020 |

- **A little graph information helps the boosted trees:** adding neighbour averages moves F1 from 0.724 to 0.769.
- **Message passing did not help here.** With the same local features, size and training budget, the network that ignores edges
  (0.764) beats GraphSAGE (0.680) and GCN (0.393). GCN has no separate path for a node's own features and suffers most.
- **Weak evidence that the real edges matter at all.** GraphSAGE with edges rewired at random inside each time step reaches F1 0.662 ± 0.057,
  within noise of 0.680 ± 0.025 with the real ones. PR-AUC does separate them (0.598 vs 0.694).
- **Nothing survives step 43**, when a large dark market closed: every model drops to F1 near zero. That matters more than the choice of model.
- Limits: the networks were trained with one untuned setting on CPU. Published GCN results on this data are higher, so read this as
  "not a free win", not as "GNNs do not work". The MLP and GraphSAGE get worse with the extra features, which also points to
  over-fitting under this budget.

![f1 by step](figures/elliptic_f1_by_step.png)

## 3. Credit scorecard (German Credit, 1,000 loans)

Weight-of-evidence bins, logistic regression and points. Age, `personal_status` and `foreign_worker` are not inputs. 20 random 49/21/30 splits;
approval at P(good) ≥ 5/6, which follows from the dataset's published 5:1 cost matrix.

| | Scorecard | Gradient boosting |
|---|---|---|
| AUC | 0.772 ± 0.023 | 0.760 ± 0.017 |
| Cost per applicant (reject everyone = 0.700) | 0.544 ± 0.047 | 0.584 ± 0.044 |

KS 0.454 ± 0.044, ECE 0.046 ± 0.015. The simple scorecard is at least as good as boosting on 490 training rows.

| Group check | Aged 25 or under vs older | "Female" as coded vs others |
|---|---|---|
| Equal-opportunity gap | -0.118 ± 0.097 | -0.005 ± 0.050 |
| ECE within group / rest | 0.130 / 0.049 | 0.083 / 0.054 |
| Predicted minus observed in group | 0.088 ± 0.057 | 0.029 ± 0.036 |
| Gap after per-group thresholds | 0.037 ± 0.147 | 0.021 ± 0.116 |

Good young applicants are approved less often, and per-group thresholds did not fix this reliably. **The sex column rests on a field whose published
coding is known to be wrong.** What this means in production: [RESPONSIBLE_AI.md](RESPONSIBLE_AI.md).

## 4. Drift (PSI)

`drift.py` compares later windows with the training period (rule of thumb: 0.10 watch, 0.25 alert). It gave a useful warning about PSI itself:

- **Card data:** the raw inputs raise an alert in every later 4-hour window (V1 reaches 1.49), but the model score barely moves (PSI at most
  0.03). With two days of data this may simply be time of day.
- **Elliptic:** at step 43, where F1 falls from 0.80 to 0.00, the score PSI is 0.24, no higher than in healthy steps (0.35 at step 41, F1 0.83).
  **PSI did not detect the failure.** It watches inputs and scores, while what changed was how illicit activity looks. Only labels show that, so
  PSI belongs next to a delayed performance check, not in place of one.

## Limits

- ULB covers two days in 2013 and has 74 test frauds. Its components were computed on the full dataset before release, a small leak nobody can undo.
- ULB has no card, merchant or device IDs, so ring detection had to use a different dataset.
- German Credit is small and old; random splits, since it has no dates.
