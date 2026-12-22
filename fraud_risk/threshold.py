"""Cost-based decisions. Costs are stated assumptions, not measured business numbers; see the README."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Costs:
    chargeback_fee: float = 15.0   # paid on top of the lost amount when a fraud gets through
    block_fixed: float = 5.0       # support contact and friction when a good customer is blocked
    block_rate: float = 0.02       # lost margin, as a share of the blocked amount

    def missed(self, amount):
        return np.asarray(amount, dtype=float) + self.chargeback_fee

    def blocked(self, amount):
        return self.block_fixed + self.block_rate * np.asarray(amount, dtype=float)


def total_cost(y, pred, amount, costs: Costs) -> float:
    y, pred = np.asarray(y), np.asarray(pred)
    fn, fp = (y == 1) & (pred == 0), (y == 0) & (pred == 1)
    return float(costs.missed(amount)[fn].sum() + costs.blocked(amount)[fp].sum())


def best_threshold(y, score, amount, costs: Costs) -> dict:
    """Exact minimiser of total cost for the rule score >= t. Call it on validation data only.

    Scans every distinct score plus 'block nothing'. Ties go to the higher threshold (fewer blocks).
    """
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="stable")
    s, yy = score[order], y[order]
    miss, block = costs.missed(amount)[order] * yy, costs.blocked(amount)[order] * (1 - yy)
    cost = miss.sum() - np.cumsum(miss) + np.cumsum(block)
    last = np.r_[s[1:] != s[:-1], True]
    cand_cost, cand_t = np.r_[miss.sum(), cost[last]], np.r_[np.inf, s[last]]
    i = int(np.argmin(cand_cost))
    return {"threshold": float(cand_t[i]), "cost": float(cand_cost[i])}


def expected_cost_rule(p, amount, costs: Costs) -> np.ndarray:
    """Block when the expected fraud loss exceeds the expected cost of blocking. Needs calibrated p."""
    p = np.asarray(p, dtype=float)
    return (p * costs.missed(amount) > (1 - p) * costs.blocked(amount)).astype(int)
