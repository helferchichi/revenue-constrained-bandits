"""Problem instances for Multi-Armed Bandits with Aggregated Revenue Constraints."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MABARCInstance:
    """Contextual multi-armed bandit instance with minimum per-arm revenue targets.

    Attributes:
        mu: Mean reward matrix of shape ``(n_arms, n_contexts)``.
        context_probs: Exogenous context arrival weights of shape ``(n_contexts,)``.
            Typically a probability distribution summing to 1; unnormalized equal
            weights (e.g. ones) can also represent total-sum formulations.
        lambdas: Minimum required aggregated revenue per arm of shape ``(n_arms,)``.
        sigma: Conditional sub-Gaussian reward noise standard deviation.
        name: Human-readable instance identifier.
        mean_reward_bounds: Optional known (lower, upper) bounds shared by all
            arm-context reward means. These bounds describe the means, while
            realized Gaussian rewards may fall outside them.
    """

    mu: np.ndarray
    context_probs: np.ndarray
    lambdas: np.ndarray
    sigma: float = 1.0
    name: str = ""
    mean_reward_bounds: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        mu = np.asarray(self.mu, dtype=float)
        probs = np.asarray(self.context_probs, dtype=float)
        lam = np.asarray(self.lambdas, dtype=float)
        if mu.ndim != 2:
            raise ValueError(f"mu must be 2D (n_arms, n_contexts), got shape {mu.shape}")
        n_arms, n_contexts = mu.shape
        if probs.shape != (n_contexts,):
            raise ValueError(
                f"context_probs shape {probs.shape} does not match n_contexts={n_contexts}"
            )
        if np.any(probs <= 0.0):
            raise ValueError("All context weights/probabilities must be strictly positive")
        if lam.shape != (n_arms,):
            raise ValueError(
                f"lambdas shape {lam.shape} does not match n_arms={n_arms}"
            )
        if self.sigma <= 0.0:
            raise ValueError("sigma must be strictly positive")
        if self.mean_reward_bounds is not None:
            lower, upper = self.mean_reward_bounds
            if not np.isfinite([lower, upper]).all() or lower > upper:
                raise ValueError("mean_reward_bounds must be finite and ordered")
            if not np.all((lower <= mu) & (mu <= upper)):
                raise ValueError("mean_reward_bounds must contain all reward means")
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "context_probs", probs)
        object.__setattr__(self, "lambdas", lam)

    @property
    def n_arms(self) -> int:
        return int(self.mu.shape[0])

    @property
    def n_contexts(self) -> int:
        return int(self.mu.shape[1])

    @property
    def kappa(self) -> int:
        """Total number of arm-context pairs K * |C|."""
        return self.n_arms * self.n_contexts

    @property
    def sampling_probs(self) -> np.ndarray:
        """Normalized context arrival probabilities summing to 1."""
        return self.context_probs / self.context_probs.sum()


def colab_kkt_instance(normalize_probs: bool = True) -> MABARCInstance:
    """Return the K=3, C=7 KKT exploratory LP instance from the original notebook.

    When ``normalize_probs=True``, context probabilities are uniform ``1/7`` and
    mean rewards are scaled by ``7`` so expected weighted coefficients ``p_c * mu``
    match the unnormalized notebook matrix. When ``normalize_probs=False``,
    unit weights are used directly to preserve ``sum_c mu_{k,c} w_{k,c}``.
    """
    mu_weighted = np.array(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.75, 0.5, 0.5, 0.5, 0.5],
            [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        ],
        dtype=float,
    )
    lambdas = np.array([2.5, 2.125, 0.3], dtype=float)
    if normalize_probs:
        probs = np.full(7, 1.0 / 7.0, dtype=float)
        return MABARCInstance(
            mu=7.0 * mu_weighted,
            context_probs=probs,
            lambdas=lambdas,
            sigma=1.0,
            name="Colab K=3, C=7 KKT Benchmark",
            mean_reward_bounds=(-12.0, 16.0),
        )
    return MABARCInstance(
        mu=mu_weighted,
        context_probs=np.ones(7, dtype=float),
        lambdas=lambdas,
        sigma=1.0,
        name="Colab K=3, C=7 KKT Benchmark (Unnormalized)",
        mean_reward_bounds=(-12.0, 12.0),
    )


def thesis_saturated_instance() -> MABARCInstance:
    """Return Instance nu from Thesis Table 4.8 (saturated arms {2, 3})."""
    weighted_mu = np.array(
        [
            [3.0, 1.0, 2.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    probs = np.full(3, 1.0 / 3.0, dtype=float)
    return MABARCInstance(
        mu=3.0 * weighted_mu,
        context_probs=probs,
        lambdas=np.array([1.0, 0.25, 0.5], dtype=float),
        sigma=1.0,
        name="Thesis Table 4.8 (Saturated Regime)",
        mean_reward_bounds=(-12.0, 12.0),
    )


def thesis_non_saturating_instance() -> MABARCInstance:
    """Return Instance nu' from Thesis Table 4.10 (no saturated revenue constraint)."""
    weighted_mu = np.array(
        [
            [3.0, 1.0, 1.0],
            [0.0, 3.0, 1.0],
            [1.0, 1.0, 3.0],
        ],
        dtype=float,
    )
    probs = np.full(3, 1.0 / 3.0, dtype=float)
    return MABARCInstance(
        mu=3.0 * weighted_mu,
        context_probs=probs,
        lambdas=np.array([1.0, 1.0, 1.0], dtype=float),
        sigma=1.0,
        name="Thesis Table 4.10 (Non-Saturating Regime)",
        mean_reward_bounds=(-12.0, 12.0),
    )


def thesis_greedy_counterexample() -> MABARCInstance:
    """Return the K=2, C=2 counterexample from Thesis Table 4.12 where Greedy fails."""
    return MABARCInstance(
        mu=np.array([[1.0, 2.0], [2.0, 1.0]], dtype=float),
        context_probs=np.array([0.5, 0.5], dtype=float),
        lambdas=np.array([0.1, 0.1], dtype=float),
        sigma=1.0,
        name="Thesis Table 4.12 (Greedy Counterexample)",
        mean_reward_bounds=(-12.0, 12.0),
    )


def margin_scaled_instance(gamma_target: float) -> MABARCInstance:
    """Construct a saturated 3x3 instance with prescribed Slater margin gamma*."""
    if gamma_target <= 0.0 or gamma_target >= 1.0:
        raise ValueError("gamma_target must lie strictly in (0, 1)")
    weighted_mu = 2.0 * np.array(
        [
            [3.0, 1.0, 2.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    probs = np.full(3, 1.0 / 3.0, dtype=float)
    lambdas = np.array([1.0, 1.0 - gamma_target, 2.0 - gamma_target], dtype=float)
    return MABARCInstance(
        mu=3.0 * weighted_mu,
        context_probs=probs,
        lambdas=lambdas,
        sigma=1.0,
        name=f"Margin-Scaled Instance (gamma*={gamma_target:.3g})",
        mean_reward_bounds=(-12.0, 18.0),
    )
