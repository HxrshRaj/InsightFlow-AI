"""UCI Adult loading and splits, identical to `fairness_ab.data` (same columns, same seeded splits).

Two encodings of the same rows are produced:
  * one-hot (`X`): what the gradient-boosting model and the MLP are trained on (105 columns on split 0, sex excluded);
  * label-encoded (`Z`): one column per original feature (13), used by Kernel SHAP, LIME and TabPFN so that
    perturbations always produce valid category values.
`Encoder.z_to_x` maps Z rows to one-hot X rows, so a model trained on X can be explained in Z space.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
        "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"]
NUM = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CAT = ["workclass", "education", "marital_status", "occupation", "relationship", "race", "native_country"]
FEATURES = NUM + CAT
SENSITIVE = ["race"]                              # sensitive attribute that IS a model input
SEX_PROXIES = ["relationship", "marital_status"]  # sex is not an input, but these encode it ("Husband"/"Wife")


def load(path: str = "fairness_ab/adult.csv") -> pd.DataFrame:
    """Read the headerless UCI Adult CSV (as fetched by fairness_ab/download.sh)."""
    df = pd.read_csv(path, header=None, names=COLS, skipinitialspace=True, na_values="?")
    df[CAT] = df[CAT].fillna("Unknown")
    df["y"] = (df["income"].str.strip().str.rstrip(".") == ">50K").astype(int)
    df["female"] = (df["sex"] == "Female").astype(int)
    return df


def split(df: pd.DataFrame, seed: int, test_frac: float = 0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Seeded random split, the same permutation logic as fairness_ab.data.split."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_test = int(len(df) * test_frac)
    return df.iloc[idx[n_test:]].reset_index(drop=True), df.iloc[idx[:n_test]].reset_index(drop=True)


@dataclass
class Encoder:
    """Fitted on the training rows only: numeric standardisation + one-hot columns + category codes."""
    mean: pd.Series
    std: pd.Series
    columns: list[str]
    categories: dict[str, list[str]]

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "Encoder":
        cats = {c: sorted(df[c].unique().tolist()) for c in CAT}
        cols = list(pd.get_dummies(df[NUM + CAT], columns=CAT, dtype=float).columns)
        return cls(df[NUM].mean(), df[NUM].std(), cols, cats)

    def x(self, df: pd.DataFrame) -> np.ndarray:
        """One-hot design matrix (float32), columns aligned to the training columns."""
        X = pd.get_dummies(df[NUM + CAT], columns=CAT, dtype=float)
        X[NUM] = (X[NUM] - self.mean) / self.std
        return X.reindex(columns=self.columns, fill_value=0.0).to_numpy(np.float32)

    def z(self, df: pd.DataFrame) -> np.ndarray:
        """Label-encoded matrix: standardised numerics, then one integer code per categorical (-1 if unseen)."""
        num = ((df[NUM] - self.mean) / self.std).to_numpy(np.float64)
        cat = np.stack([df[c].map({v: i for i, v in enumerate(self.categories[c])}).fillna(-1).to_numpy()
                        for c in CAT], axis=1)
        return np.concatenate([num, cat], axis=1)

    def z_to_x(self, Z: np.ndarray) -> np.ndarray:
        """Map label-encoded rows back to one-hot rows (used to explain X-space models in Z space)."""
        Z = np.atleast_2d(Z)
        X = np.zeros((len(Z), len(self.columns)), dtype=np.float32)
        col = {c: i for i, c in enumerate(self.columns)}
        num_idx = [col[c] for c in NUM]
        X[:, num_idx] = Z[:, : len(NUM)]
        rows = np.arange(len(Z))
        for j, c in enumerate(CAT):
            lookup = np.array([col[f"{c}_{v}"] for v in self.categories[c]])
            codes = np.rint(Z[:, len(NUM) + j]).astype(int)
            ok = (codes >= 0) & (codes < len(lookup))
            X[rows[ok], lookup[codes[ok]]] = 1.0
        return X

    def groups(self) -> dict[str, list[int]]:
        """Original feature -> indices of its one-hot columns (numerics map to themselves)."""
        out = {f: [] for f in FEATURES}
        for i, c in enumerate(self.columns):
            out[c if c in NUM else next(f for f in CAT if c.startswith(f + "_"))].append(i)
        return out


@dataclass
class Splits:
    """fit/es/cal/test partitions of one seeded split. `es` = early stopping, `cal` = conformal calibration."""
    enc: Encoder
    frames: dict[str, pd.DataFrame]

    def X(self, part: str) -> np.ndarray:
        return self.enc.x(self.frames[part])

    def Z(self, part: str) -> np.ndarray:
        return self.enc.z(self.frames[part])

    def y(self, part: str) -> np.ndarray:
        return self.frames[part]["y"].to_numpy()

    def female(self, part: str) -> np.ndarray:
        return self.frames[part]["female"].to_numpy()


def make_splits(df: pd.DataFrame, seed: int) -> Splits:
    """70/30 train/test as in fairness_ab (`split(df, seed)`); the train part is split 75/25 into fit/holdout with
    seed+1000 as in fairness_ab.audit, and the holdout is halved into early-stopping and calibration sets."""
    train, test = split(df, seed)
    fit, hold = split(train, seed + 1000, test_frac=0.25)
    es, cal = split(hold, seed + 2000, test_frac=0.5)
    return Splits(Encoder.fit(fit), {"fit": fit, "es": es, "cal": cal, "test": test})
