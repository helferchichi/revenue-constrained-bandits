"""Online learning policies for MAB-ARC: OLP, OPLP, Greedy, and Context-Free."""

from abc import ABC, abstractmethod

import numpy as np

from .instance import MABARCInstance
from .lp_oracle import solve_planning_lp


class BaseMABARCPolicy(ABC):
    """Base class tracking empirical statistics across arm-context pairs."""

    name: str = "Policy"

    def __init__(
        self,
        instance: MABARCInstance,
        seed: int = 0,
        ucb_scale: float = 1.0,
        init_ucb: float | None = None,
        init_lcb: float | None = None,
    ) -> None:
        self.instance = instance
        self.rng = np.random.default_rng(seed)
        self.ucb_scale = float(ucb_scale)
        lower, upper = instance.mean_reward_bounds or (None, None)
        self.init_ucb = upper if init_ucb is None else float(init_ucb)
        self.init_lcb = lower if init_lcb is None else float(init_lcb)
        if self.init_ucb is not None and not np.isfinite(self.init_ucb):
            raise ValueError("init_ucb must be finite")
        if self.init_lcb is not None and not np.isfinite(self.init_lcb):
            raise ValueError("init_lcb must be finite")
        if self.init_ucb is not None and self.init_lcb is not None and self.init_lcb > self.init_ucb:
            raise ValueError("init_lcb cannot exceed init_ucb")

        self.counts = np.zeros((instance.n_arms, instance.n_contexts), dtype=float)
        self.reward_sums = np.zeros((instance.n_arms, instance.n_contexts), dtype=float)
        self.t = 0
        self.fallback_count = 0

    def _empirical_means(self) -> np.ndarray:
        return np.divide(
            self.reward_sums,
            self.counts,
            out=np.zeros_like(self.reward_sums),
            where=self.counts > 0,
        )

    def _confidence_estimates(self, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        means = self._empirical_means()
        radius = np.where(
            self.counts > 0,
            self.ucb_scale
            * self.instance.sigma
            * np.sqrt(
                2.0 * np.log(2.0 * self.instance.kappa * max(t, 2))
                / np.maximum(self.counts, 1.0)
            ),
            0.0,
        )
        initial_upper = self.init_ucb if self.init_ucb is not None else np.inf
        initial_lower = self.init_lcb if self.init_lcb is not None else -np.inf
        ucb = np.where(self.counts > 0, means + radius, initial_upper)
        lcb = np.where(self.counts > 0, means - radius, initial_lower)
        return means, ucb, lcb

    def _warmup_allocation(self) -> np.ndarray:
        """Sample the first unseen arm in incomplete contexts."""
        weights = np.full_like(self.counts, 1.0 / self.instance.n_arms)
        for c in range(self.instance.n_contexts):
            unseen = np.flatnonzero(self.counts[:, c] == 0)
            if unseen.size:
                weights[:, c] = 0.0
                weights[unseen[0], c] = 1.0
        return weights

    @abstractmethod
    def compute_allocation(self, context: int) -> np.ndarray:
        """Return the full allocation matrix for every possible current context.

        For a fixed policy state, column c must give the distribution that
        would be used if the current context were c.
        """

    def select_action(self, context: int) -> tuple[int, np.ndarray]:
        """Compute round allocation ``w(t)`` and sample an arm for ``context``."""
        self.t += 1
        w_t = self.compute_allocation(context)
        arm = int(self.rng.choice(self.instance.n_arms, p=w_t[:, context]))
        return arm, w_t

    def update(self, arm: int, context: int, reward: float) -> None:
        """Record observed semi-bandit feedback."""
        self.counts[arm, context] += 1.0
        self.reward_sums[arm, context] += reward


class OLPPolicy(BaseMABARCPolicy):
    """Optimistic Linear Programming (Algorithm 24): ``LP(UCB(t), UCB(t))``."""

    name = "OLP"

    def compute_allocation(self, context: int) -> np.ndarray:
        if self.init_ucb is None and np.any(self.counts == 0):
            return self._warmup_allocation()
        _, ucb, _ = self._confidence_estimates(self.t)
        sol = solve_planning_lp(
            ucb,
            ucb,
            self.instance.context_probs,
            self.instance.lambdas,
            slack_penalty=1e4,
        )
        return sol.weights


class OPLPPolicy(BaseMABARCPolicy):
    """Optimistic-Pessimistic Linear Programming (Algorithm 25).

    Solves ``LP(UCB(t), LCB(t))`` when feasible and falls back to ``LP(UCB(t), UCB(t))``
    otherwise.
    """

    name = "OPLP"

    def compute_allocation(self, context: int) -> np.ndarray:
        if (self.init_ucb is None or self.init_lcb is None) and np.any(self.counts == 0):
            return self._warmup_allocation()
        _, ucb, lcb = self._confidence_estimates(self.t)
        sol = solve_planning_lp(
            ucb, lcb, self.instance.context_probs, self.instance.lambdas
        )
        if not sol.feasible:
            self.fallback_count += 1
            sol = solve_planning_lp(
                ucb,
                ucb,
                self.instance.context_probs,
                self.instance.lambdas,
                slack_penalty=1e4,
            )
        return sol.weights


class GreedyLPPolicy(BaseMABARCPolicy):
    """Plug-in Greedy LP baseline: explores each arm once per context, then solves ``LP(mu_hat, mu_hat)``."""

    name = "Greedy"

    def compute_allocation(self, context: int) -> np.ndarray:
        means = self._empirical_means()
        sol = solve_planning_lp(
            means,
            means,
            self.instance.context_probs,
            self.instance.lambdas,
            slack_penalty=1e4,
        )
        weights = sol.weights.copy()
        for c in range(self.instance.n_contexts):
            unseen = np.flatnonzero(self.counts[:, c] == 0)
            if unseen.size:
                weights[:, c] = 0.0
                weights[unseen[0], c] = 1.0
        return weights


class ContextFreeOLPPolicy(BaseMABARCPolicy):
    """Context-agnostic OLP ablation that ignores context identity when optimizing."""

    name = "Context-Free OLP"

    def compute_allocation(self, context: int) -> np.ndarray:
        n_k = self.counts.sum(axis=1)
        unseen = np.flatnonzero(n_k == 0)
        if self.init_ucb is None and unseen.size:
            weights = np.zeros_like(self.counts)
            weights[unseen[0], :] = 1.0
            return weights
        sum_k = self.reward_sums.sum(axis=1)
        mean_k = np.divide(sum_k, n_k, out=np.zeros(self.instance.n_arms), where=n_k > 0)
        rad_k = np.where(
            n_k > 0,
            self.ucb_scale
            * self.instance.sigma
            * np.sqrt(
                2.0
                * np.log(2.0 * self.instance.n_arms * max(self.t, 2))
                / np.maximum(n_k, 1.0)
            ),
            0.0,
        )
        ucb_k = mean_k + rad_k
        if unseen.size:
            ucb_k[unseen] = self.init_ucb
        ucb_1c = ucb_k[:, None]
        p_1c = np.array([self.instance.context_probs.sum()], dtype=float)
        sol = solve_planning_lp(
            ucb_1c, ucb_1c, p_1c, self.instance.lambdas, slack_penalty=1e4
        )
        return np.broadcast_to(
            sol.weights, (self.instance.n_arms, self.instance.n_contexts)
        ).copy()
