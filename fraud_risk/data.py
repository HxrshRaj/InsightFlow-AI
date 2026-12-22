"""Loaders for the three public datasets. Fetch them first with fraud_risk/download.sh."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
RESULTS = Path(__file__).resolve().parent / "results"
FIGURES = Path(__file__).resolve().parent / "figures"

# ---------------------------------------------------------------- ULB credit card
ULB_FEATURES = [f"V{i}" for i in range(1, 29)] + ["log_amount"]


def load_ulb(path: Path = DATA / "creditcard.csv") -> pd.DataFrame:
    """Sorted by time, exact duplicate rows removed (they could otherwise straddle a split)."""
    df = pd.read_csv(path).drop_duplicates()
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    df["log_amount"] = np.log1p(df["Amount"])
    return df


def time_split(df: pd.DataFrame, train: float = 0.6, val: float = 0.2, col: str = "Time"):
    """Past -> train, next -> validation, latest -> test. A timestamp never appears in two splits."""
    t = df[col].to_numpy()
    if (np.diff(t) < 0).any():
        raise ValueError("data must be sorted by time")
    c1, c2 = t[int(len(t) * train)], t[int(len(t) * (train + val))]
    return (df[t < c1].reset_index(drop=True), df[(t >= c1) & (t < c2)].reset_index(drop=True),
            df[t >= c2].reset_index(drop=True))


# ---------------------------------------------------------------- Elliptic
def load_elliptic(root: Path = DATA) -> dict:
    """y: 1 = illicit, 0 = licit, -1 = unknown. Column 0 of the raw features is the time step and is kept apart.

    The remaining 165 features are 93 local ones plus 72 one-hop neighbour aggregates made by the dataset's authors.
    """
    cache = root / "elliptic.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    f = pd.read_csv(root / "elliptic_txs_features.csv.zip", header=None)
    c = pd.read_csv(root / "elliptic_txs_classes.csv.zip")
    e = pd.read_csv(root / "elliptic_txs_edgelist.csv.zip")
    ids = f[0].to_numpy()
    lab = c.set_index("txId")["class"].astype(str).reindex(ids).map({"1": 1, "2": 0, "unknown": -1}).to_numpy()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    edges = np.stack([pos.loc[e["txId1"]].to_numpy(), pos.loc[e["txId2"]].to_numpy()])
    out = {"ids": ids, "step": f[1].to_numpy().astype(np.int64), "x": f.iloc[:, 2:].to_numpy(dtype=np.float32),
           "y": lab.astype(np.int64), "edges": edges.astype(np.int64)}
    np.savez(cache, **out)
    return out


N_LOCAL = 93  # local features come first, then the 72 neighbour aggregates

# ---------------------------------------------------------------- German credit
GERMAN_COLS = ["checking", "duration", "history", "purpose", "amount", "savings", "employment", "installment_rate",
               "personal_status", "other_debtors", "residence", "property", "age", "other_installments", "housing",
               "existing_credits", "job", "dependents", "telephone", "foreign_worker", "target"]
GERMAN_NUM = ["duration", "amount", "installment_rate", "residence", "existing_credits", "dependents"]
# Not model inputs: age and personal_status are the audited attributes, foreign_worker is a nationality proxy.
GERMAN_PROTECTED = ["age", "personal_status", "foreign_worker"]
GERMAN_CAT = [c for c in GERMAN_COLS if c not in GERMAN_NUM + GERMAN_PROTECTED + ["target"]]


def load_german(path: Path = DATA / "german.data") -> pd.DataFrame:
    df = pd.read_csv(path, sep=" ", header=None, names=GERMAN_COLS)
    df["bad"] = (df["target"] == 2).astype(int)
    df["young"] = (df["age"] <= 25).astype(int)
    df["female_as_coded"] = df["personal_status"].isin(["A92", "A95"]).astype(int)
    return df
