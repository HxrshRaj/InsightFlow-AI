"""Exports the offline model comparison's per-row test predictions for the R reproduction.

python -m fairness_ab.export_predictions  -> fairness_ab/results/offline_predictions.csv
Same data split, features and models as ab.offline_model_ab(seed=0). Columns: y (true label),
pred_a (logistic regression), pred_b (gradient boosting). No personal attributes are exported.
"""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from fairness_ab import data


def predictions(seed: int = 0) -> pd.DataFrame:
    df = data.load()
    train, test = data.split(df, seed)
    Xtr = data.design_matrix(train)
    Xte = data.design_matrix(test, Xtr.columns)
    ytr, yte = train["y"].to_numpy(), test["y"].to_numpy()
    a = LogisticRegression(max_iter=1000).fit(Xtr, ytr).predict(Xte)
    b = HistGradientBoostingClassifier(random_state=seed).fit(Xtr, ytr).predict(Xte)
    return pd.DataFrame({"y": yte, "pred_a": a, "pred_b": b})


def main():
    p = predictions()
    p.to_csv("fairness_ab/results/offline_predictions.csv", index=False, lineterminator="\n")
    print(f"{len(p)} rows; acc A={(p.y == p.pred_a).mean():.6f} B={(p.y == p.pred_b).mean():.6f}; "
          f"A right B wrong={int(((p.pred_a == p.y) & (p.pred_b != p.y)).sum())} "
          f"A wrong B right={int(((p.pred_a != p.y) & (p.pred_b == p.y)).sum())}")


if __name__ == "__main__":
    main()
