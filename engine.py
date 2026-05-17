"""
Parametric Monte Carlo — synthetic monthly returns (normal), fee drag, contributions/withdrawals.
"""

from __future__ import annotations

from math import sqrt
from typing import Any, Dict, List, Tuple

import numpy as np

PRESETS: Dict[str, Dict[str, float]] = {
    "conservative": {"return_pct": 4.5, "volatility_pct": 5.0},
    "balanced": {"return_pct": 6.5, "volatility_pct": 10.0},
    "growth": {"return_pct": 8.0, "volatility_pct": 14.0},
    "high_growth": {"return_pct": 9.5, "volatility_pct": 18.0},
}


def _monthly_params(
    annual_return_pct: float,
    annual_volatility_pct: float,
    annual_fee_pct: float,
) -> Tuple[float, float, float]:
    monthly_mean = (1.0 + annual_return_pct / 100.0) ** (1.0 / 12.0) - 1.0
    monthly_std = (annual_volatility_pct / 100.0) / sqrt(12.0)
    monthly_fee = (annual_fee_pct / 100.0) / 12.0
    return monthly_mean, monthly_std, monthly_fee


def _simulate_core(
    starting_value: float,
    annual_contribution: float,
    withdrawal_rate_pct: float,
    annual_return_pct: float,
    annual_volatility_pct: float,
    annual_fee_pct: float,
    years: int,
    num_simulations: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, List[float], List[float], List[float]]:
    months = int(years) * 12
    monthly_mean, monthly_std, monthly_fee = _monthly_params(
        annual_return_pct, annual_volatility_pct, annual_fee_pct
    )
    monthly_contribution = annual_contribution / 12.0
    monthly_withdrawal = (starting_value * withdrawal_rate_pct / 100.0) / 12.0

    drawn = rng.normal(monthly_mean, monthly_std, size=(num_simulations, months))
    net_r = drawn - monthly_fee

    balances = np.empty((num_simulations, months), dtype=np.float64)
    balances[:, 0] = (
        starting_value * (1.0 + net_r[:, 0]) - monthly_withdrawal + monthly_contribution
    )
    for m in range(1, months):
        balances[:, m] = (
            balances[:, m - 1] * (1.0 + net_r[:, m])
            - monthly_withdrawal
            + monthly_contribution
        )

    final_balances = balances[:, -1]
    survived = np.min(balances, axis=1) > 0.0

    yearly_p10: List[float] = []
    yearly_p50: List[float] = []
    yearly_p90: List[float] = []
    for y in range(1, years + 1):
        idx = y * 12 - 1
        col = balances[:, idx]
        yearly_p10.append(float(np.percentile(col, 10.0)))
        yearly_p50.append(float(np.percentile(col, 50.0)))
        yearly_p90.append(float(np.percentile(col, 90.0)))

    return final_balances, survived, yearly_p10, yearly_p50, yearly_p90


def run_parametric_simulation(
    starting_value: float,
    annual_contribution: float,
    withdrawal_rate_pct: float,
    annual_return_pct: float,
    annual_volatility_pct: float,
    annual_fee_pct: float,
    years: int,
    num_simulations: int = 5000,
    *,
    preset_label: str = "custom",
) -> Dict[str, Any]:
    rng = np.random.default_rng()

    final_fee, surv_fee, y10, y50, y90 = _simulate_core(
        starting_value,
        annual_contribution,
        withdrawal_rate_pct,
        annual_return_pct,
        annual_volatility_pct,
        annual_fee_pct,
        years,
        num_simulations,
        rng,
    )

    final_no_fee, _, _, _, _ = _simulate_core(
        starting_value,
        annual_contribution,
        withdrawal_rate_pct,
        annual_return_pct,
        annual_volatility_pct,
        0.0,
        years,
        num_simulations,
        rng,
    )

    med_fee = float(np.median(final_fee))
    med_no = float(np.median(final_no_fee))

    inputs: Dict[str, Any] = {
        "starting_value": starting_value,
        "annual_contribution": annual_contribution,
        "withdrawal_rate_pct": withdrawal_rate_pct,
        "preset": preset_label,
        "annual_return_pct": annual_return_pct,
        "annual_volatility_pct": annual_volatility_pct,
        "annual_fee_pct": annual_fee_pct,
        "years": years,
        "num_simulations": num_simulations,
    }

    return {
        "survival_probability": float(100.0 * np.mean(surv_fee)),
        "median_final_value": med_fee,
        "p10_final_value": float(np.percentile(final_fee, 10.0)),
        "p90_final_value": float(np.percentile(final_fee, 90.0)),
        "fee_drag_dollars": med_no - med_fee,
        "yearly_p10": y10,
        "yearly_p50": y50,
        "yearly_p90": y90,
        "num_simulations": num_simulations,
        "inputs": inputs,
    }
