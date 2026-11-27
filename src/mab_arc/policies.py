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
        init_ucb: float = 12.0,
        init_lcb: float = -12.0,
    ) -> None:
        self.instance = instance
        self.rng = np.random.default_rng(seed)
        self.ucb_scale = float(ucb_scale)
        self.init_ucb = float(init_ucb)
        self.init_lcb = float(init_lcb)

        self.counts = np.zeros((instance.n_arms, instance.n_contexts), dtype=float)
        self.reward_sums = np.zeros((instance.n_arms, instance.n_contexts), dtype=float)
        self.t = 0
        self.fallback_count = 0

    def _confidence_estimates(self, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        means = np.divide(
            self.reward_sums,
            self.counts,
            out=np.zeros_like(self.reward_sums),
            where=self.counts > 0,
        )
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
        ucb = np.where(self.counts > 0, means + radius, self.init_ucb)
        lcb = np.where(self.counts > 0, means - radius, self.init_lcb)
        return means, ucb, lcb

    @abstractmethod
    def compute_allocation(self, context: int) -> np.ndarray:
        """Return allocation matrix w(t) of shape ``(n_arms, n_contexts)``."""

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
        unvisited = np.where(self.counts[:, context] == 0)[0]
        if unvisited.size > 0:
            w = np.zeros((self.instance.n_arms, self.instance.n_contexts), dtype=float)
            w[int(unvisited[0]), context] = 1.0
            means, _, _ = self._confidence_estimates(self.t)
            fallback_sol = solve_planning_lp(
                means,
                means,
                self.instance.context_probs,
                self.instance.lambdas,
                slack_penalty=1e4,
            )
            for c in range(self.instance.n_contexts):
                if c != context:
                    w[:, c] = fallback_sol.weights[:, c]
            return w

        means, _, _ = self._confidence_estimates(self.t)
        sol = solve_planning_lp(
            means,
            means,
            self.instance.context_probs,
            self.instance.lambdas,
            slack_penalty=1e4,
        )
        return sol.weights


class ContextFreeOLPPolicy(BaseMABARCPolicy):
    """Context-agnostic OLP ablation that ignores context identity when optimizing."""

    name = "Context-Free OLP"

    def compute_allocation(self, context: int) -> np.ndarray:
        n_k = self.counts.sum(axis=1)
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
        ucb_k = np.where(n_k > 0, mean_k + rad_k, self.init_ucb)
        ucb_1c = ucb_k[:, None]
        p_1c = np.array([self.instance.context_probs.sum()], dtype=float)
        sol = solve_planning_lp(
            ucb_1c, ucb_1c, p_1c, self.instance.lambdas, slack_penalty=1e4
        )
        return np.broadcast_to(
            sol.weights, (self.instance.n_arms, self.instance.n_contexts)
        ).copy()
