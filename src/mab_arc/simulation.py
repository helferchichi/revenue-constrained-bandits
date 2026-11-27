"""Simulation runner for multi-seed MAB-ARC policy evaluation."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .instance import MABARCInstance
from .lp_oracle import solve_planning_lp
from .policies import BaseMABARCPolicy


@dataclass
class EpisodeResult:
    """Cumulative regret and constraint violation trajectories from one run."""

    policy_name: str
    cum_regret: np.ndarray
    cum_violation: np.ndarray
    cum_revenue: np.ndarray
    fallback_count: int
    final_counts: np.ndarray


@dataclass
class BenchmarkResult:
    """Aggregated multi-seed trajectories for a single policy."""

    policy_name: str
    horizon: int
    n_runs: int
    regret_mean: np.ndarray
    regret_std: np.ndarray
    violation_mean: np.ndarray
    violation_std: np.ndarray
    revenue_mean: np.ndarray
    revenue_std: np.ndarray
    mean_fallbacks: float
    final_regrets: np.ndarray
    final_violations: np.ndarray


def run_episode(
    instance: MABARCInstance,
    policy_factory: Callable[[MABARCInstance, int], BaseMABARCPolicy],
    horizon: int,
    seed: int = 0,
) -> EpisodeResult:
    """Simulate a single ``horizon``-round episode on ``instance``."""
    rng = np.random.default_rng(seed)
    oracle = solve_planning_lp(
        instance.mu, instance.mu, instance.context_probs, instance.lambdas
    )
    if not oracle.feasible:
        raise ValueError("Instance planning LP is infeasible")
    f_star = oracle.objective

    policy = policy_factory(instance, seed + 10_000)
    contexts = rng.choice(instance.n_contexts, size=horizon, p=instance.sampling_probs)
    noises = rng.normal(0.0, instance.sigma, size=horizon)

    cum_regret = np.empty(horizon, dtype=float)
    cum_violation = np.empty(horizon, dtype=float)
    cum_revenue = np.empty(horizon, dtype=float)
    reg_acc = 0.0
    viol_acc = 0.0
    rev_acc = 0.0

    for idx in range(horizon):
        c_t = int(contexts[idx])
        k_t, w_t = policy.select_action(c_t)
        reward = float(instance.mu[k_t, c_t] + noises[idx])
        policy.update(k_t, c_t, reward)

        f_t = float(np.sum(instance.context_probs[None, :] * instance.mu * w_t))
        g_t = np.sum(instance.context_probs[None, :] * instance.mu * w_t, axis=1)

        reg_acc += max(0.0, f_star - f_t)
        viol_acc += float(np.sum(np.maximum(0.0, instance.lambdas - g_t)))
        rev_acc += f_t

        cum_regret[idx] = reg_acc
        cum_violation[idx] = viol_acc
        cum_revenue[idx] = rev_acc

    return EpisodeResult(
        policy_name=policy.name,
        cum_regret=cum_regret,
        cum_violation=cum_violation,
        cum_revenue=cum_revenue,
        fallback_count=policy.fallback_count,
        final_counts=policy.counts.copy(),
    )


def run_benchmark(
    instance: MABARCInstance,
    policy_factories: dict[str, Callable[[MABARCInstance, int], BaseMABARCPolicy]],
    horizon: int,
    n_runs: int = 5,
    base_seed: int = 0,
) -> dict[str, BenchmarkResult]:
    """Run all policies across ``n_runs`` seeds and aggregate mean and std curves."""
    results: dict[str, BenchmarkResult] = {}
    for label, factory in policy_factories.items():
        episodes = [
            run_episode(instance, factory, horizon=horizon, seed=base_seed + r)
            for r in range(n_runs)
        ]
        reg_mat = np.vstack([ep.cum_regret for ep in episodes])
        viol_mat = np.vstack([ep.cum_violation for ep in episodes])
        rev_mat = np.vstack([ep.cum_revenue for ep in episodes])
        results[label] = BenchmarkResult(
            policy_name=label,
            horizon=horizon,
            n_runs=n_runs,
            regret_mean=reg_mat.mean(axis=0),
            regret_std=reg_mat.std(axis=0),
            violation_mean=viol_mat.mean(axis=0),
            violation_std=viol_mat.std(axis=0),
            revenue_mean=rev_mat.mean(axis=0),
            revenue_std=rev_mat.std(axis=0),
            mean_fallbacks=float(np.mean([ep.fallback_count for ep in episodes])),
            final_regrets=reg_mat[:, -1],
            final_violations=viol_mat[:, -1],
        )
    return results
