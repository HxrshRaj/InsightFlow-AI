"""TabPFN v2 (Hollmann et al., Nature 2025) as a tabular foundation-model baseline. Optional: `pip install tabpfn`.

The `tabpfn` package defaults to newer checkpoints (v2.5+) whose download requires an interactive browser login
and license acceptance. This module pins the v2 checkpoint, which downloads from Hugging Face without a login.
"""
from __future__ import annotations

import inspect

import numpy as np


def make_tabpfn(categorical: list[int], seed: int = 0, n_estimators: int = 4):
    """A CPU TabPFN v2 classifier. Keyword arguments are passed only if the installed version accepts them."""
    from tabpfn import TabPFNClassifier
    wanted = {"device": "cpu", "random_state": seed, "n_estimators": n_estimators,
              "categorical_features_indices": categorical, "ignore_pretraining_limits": True}
    accepted = inspect.signature(TabPFNClassifier.__init__).parameters
    kwargs = {k: v for k, v in wanted.items() if k in accepted}
    if hasattr(TabPFNClassifier, "create_default_for_version"):
        from tabpfn.constants import ModelVersion
        return TabPFNClassifier.create_default_for_version(ModelVersion.V2, **kwargs)
    return TabPFNClassifier(**kwargs)


def tabpfn_proba(Z_train: np.ndarray, y_train: np.ndarray, Z_test: np.ndarray, categorical: list[int],
                 seed: int = 0, chunk: int = 2000) -> np.ndarray:
    """Fit on (Z_train, y_train) — in-context, no gradient training — and return P(y=1) for Z_test (in chunks)."""
    clf = make_tabpfn(categorical, seed)
    clf.fit(Z_train, y_train)
    return np.concatenate([clf.predict_proba(Z_test[i:i + chunk])[:, 1] for i in range(0, len(Z_test), chunk)])
