"""Offline linear programming oracle, duals, and KKT diagnostics for MAB-ARC."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class LPSolution:
    """Solution and dual variables of the MAB-ARC planning linear program."""

    weights: np.ndarray
    objective: float
    arm_revenues: np.ndarray
    feasible: bool
    dual_revenue: np.ndarray | None = None
    dual_simplex: np.ndarray | None = None
    dual_nonneg: np.ndarray | None = None
    active_arms: tuple[int, ...] = ()
    active_sparsity: tuple[tuple[int, int], ...] = ()
    used_slack_fallback: bool = False


def _extract_active_sets(
    weights: np.ndarray,
    arm_revenues: np.ndarray,
    lambdas: np.ndarray,
    tol: float = 1e-6,
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    active_arms = tuple(int(k) for k in np.where(arm_revenues - lambdas <= tol)[0])
    k_idx, c_idx = np.where(weights <= tol)
    active_sparsity = tuple((int(k), int(c)) for k, c in zip(k_idx, c_idx))
    return active_arms, active_sparsity


def _solve_soft_slack_lp(
    mu_obj: np.ndarray,
    mu_cons: np.ndarray,
    context_probs: np.ndarray,
    lambdas: np.ndarray,
    slack_penalty: float = 1e4,
) -> LPSolution:
    """Solve minimum-violation LP relaxation when hard constraints are infeasible."""
    n_arms, n_contexts = mu_obj.shape
    n_w = n_arms * n_contexts

    # Variables: [w (n_w), slack s >= 0 (n_arms)]
    c_vec = np.concatenate(
        [-(context_probs[None, :] * mu_obj).ravel(), np.full(n_arms, slack_penalty)]
    )

    A_ub = np.zeros((n_arms, n_w + n_arms), dtype=float)
    for k in range(n_arms):
        A_ub[k, k * n_contexts : (k + 1) * n_contexts] = -(context_probs * mu_cons[k, :])
        A_ub[k, n_w + k] = -1.0
    b_ub = -lambdas

    A_eq = np.zeros((n_contexts, n_w + n_arms), dtype=float)
    for c in range(n_contexts):
        A_eq[c, c : n_w : n_contexts] = 1.0
    b_eq = np.ones(n_contexts, dtype=float)

    bounds = [(0.0, 1.0)] * n_w + [(0.0, None)] * n_arms
    res = linprog(
        c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs"
    )
    if not res.success:
        w = np.full((n_arms, n_contexts), 1.0 / n_arms)
        revs = np.sum(context_probs[None, :] * mu_cons * w, axis=1)
        active_arms, active_sparsity = _extract_active_sets(w, revs, lambdas)
        return LPSolution(
            weights=w,
            objective=float(np.sum(context_probs[None, :] * mu_obj * w)),
            arm_revenues=revs,
            feasible=False,
            active_arms=active_arms,
            active_sparsity=active_sparsity,
            used_slack_fallback=True,
        )

    w = np.clip(res.x[:n_w].reshape(n_arms, n_contexts), 0.0, 1.0)
    col_sums = w.sum(axis=0, keepdims=True)
    w = np.divide(w, col_sums, out=np.full_like(w, 1.0 / n_arms), where=col_sums > 0)
    revs = np.sum(context_probs[None, :] * mu_cons * w, axis=1)
    active_arms, active_sparsity = _extract_active_sets(w, revs, lambdas)
    return LPSolution(
        weights=w,
        objective=float(np.sum(context_probs[None, :] * mu_obj * w)),
        arm_revenues=revs,
        feasible=False,
        active_arms=active_arms,
        active_sparsity=active_sparsity,
        used_slack_fallback=True,
    )


def solve_planning_lp(
    mu_obj: np.ndarray,
    mu_cons: np.ndarray,
    context_probs: np.ndarray,
    lambdas: np.ndarray,
    slack_penalty: float | None = None,
) -> LPSolution:
    """Solve ``LP(mu_obj, mu_cons)`` via SciPy HiGHS with optional soft-slack fallback.

    Maximizes ``sum_c p_c mu_obj[:, c]^T w[:, c]`` subject to
    ``sum_c p_c mu_cons[k, c] w[k, c] >= lambdas[k]`` and ``w[:, c] in Delta_K``.
    """
    mu_obj = np.asarray(mu_obj, dtype=float)
    mu_cons = np.asarray(mu_cons, dtype=float)
    context_probs = np.asarray(context_probs, dtype=float)
    lambdas = np.asarray(lambdas, dtype=float)

    n_arms, n_contexts = mu_obj.shape
    c_vec = -(context_probs[None, :] * mu_obj).ravel()

    A_ub = np.zeros((n_arms, n_arms * n_contexts), dtype=float)
    for k in range(n_arms):
        A_ub[k, k * n_contexts : (k + 1) * n_contexts] = -(context_probs * mu_cons[k, :])
    b_ub = -lambdas

    A_eq = np.zeros((n_contexts, n_arms * n_contexts), dtype=float)
    for c in range(n_contexts):
        A_eq[c, c::n_contexts] = 1.0
    b_eq = np.ones(n_contexts, dtype=float)

    res = linprog(
        c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs"
    )
    if not res.success:
        if slack_penalty is not None:
            return _solve_soft_slack_lp(
                mu_obj, mu_cons, context_probs, lambdas, slack_penalty=slack_penalty
            )
        return LPSolution(
            weights=np.empty((n_arms, n_contexts)),
            objective=-np.inf,
            arm_revenues=np.full(n_arms, -np.inf),
            feasible=False,
        )

    w = np.clip(res.x.reshape(n_arms, n_contexts), 0.0, 1.0)
    col_sums = w.sum(axis=0, keepdims=True)
    w = np.divide(w, col_sums, out=np.full_like(w, 1.0 / n_arms), where=col_sums > 0)

    obj = float(np.sum(context_probs[None, :] * mu_obj * w))
    revs = np.sum(context_probs[None, :] * mu_cons * w, axis=1)

    # For min c^T x with A_ub x <= b_ub (c = -p*mu_obj, A_ub x = -g_k),
    # SciPy's dual objective is b_ub^T y_ub + b_eq^T y_eq + l^T y_lo = -res.fun.
    # For max f + alpha^T(g - lam) - nu^T(1^T w_c - 1) + beta^T w:
    # alpha_k = -res.ineqlin.marginals >= 0 and nu_c = -res.eqlin.marginals.
    dual_revenue = None
    dual_simplex = None
    dual_nonneg = None
    if hasattr(res, "ineqlin") and res.ineqlin is not None:
        dual_revenue = np.maximum(0.0, -np.asarray(res.ineqlin.marginals, dtype=float))
    if hasattr(res, "eqlin") and res.eqlin is not None:
        dual_simplex = -np.asarray(res.eqlin.marginals, dtype=float)
    if hasattr(res, "lower") and res.lower is not None:
        dual_nonneg = np.maximum(0.0, np.asarray(res.lower.marginals, dtype=float)).reshape(
            n_arms, n_contexts
        )

    active_arms, active_sparsity = _extract_active_sets(w, revs, lambdas)
    return LPSolution(
        weights=w,
        objective=obj,
        arm_revenues=revs,
        feasible=True,
        dual_revenue=dual_revenue,
        dual_simplex=dual_simplex,
        dual_nonneg=dual_nonneg,
        active_arms=active_arms,
        active_sparsity=active_sparsity,
    )


def solve_planning_lp_cvxpy(
    mu_obj: np.ndarray,
    mu_cons: np.ndarray,
    context_probs: np.ndarray,
    lambdas: np.ndarray,
) -> LPSolution:
    """Solve ``LP(mu_obj, mu_cons)`` via CVXPY to cross-check dual variables."""
    import cvxpy as cp

    mu_obj = np.asarray(mu_obj, dtype=float)
    mu_cons = np.asarray(mu_cons, dtype=float)
    context_probs = np.asarray(context_probs, dtype=float)
    lambdas = np.asarray(lambdas, dtype=float)

    n_arms, n_contexts = mu_obj.shape
    w = cp.Variable((n_arms, n_contexts), nonneg=True)
    weighted_obj = cp.multiply(context_probs[None, :] * mu_obj, w)
    weighted_cons = cp.sum(cp.multiply(context_probs[None, :] * mu_cons, w), axis=1)

    c_rev = weighted_cons >= lambdas
    c_simp = cp.sum(w, axis=0) == 1.0
    prob = cp.Problem(cp.Maximize(cp.sum(weighted_obj)), [c_rev, c_simp])
    opt = float(prob.solve())
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or w.value is None:
        return LPSolution(
            weights=np.empty((n_arms, n_contexts)),
            objective=-np.inf,
            arm_revenues=np.full(n_arms, -np.inf),
            feasible=False,
        )

    w_val = np.clip(np.asarray(w.value, dtype=float), 0.0, 1.0)
    w_val /= w_val.sum(axis=0, keepdims=True)
    revs = np.sum(context_probs[None, :] * mu_cons * w_val, axis=1)
    dual_revenue = np.maximum(0.0, np.asarray(c_rev.dual_value, dtype=float))
    dual_simplex = np.asarray(c_simp.dual_value, dtype=float)
    eff = context_probs[None, :] * (mu_obj + dual_revenue[:, None] * mu_cons)
    dual_nonneg = np.maximum(0.0, dual_simplex[None, :] - eff)

    active_arms, active_sparsity = _extract_active_sets(w_val, revs, lambdas)
    return LPSolution(
        weights=w_val,
        objective=opt,
        arm_revenues=revs,
        feasible=True,
        dual_revenue=dual_revenue,
        dual_simplex=dual_simplex,
        dual_nonneg=dual_nonneg,
        active_arms=active_arms,
        active_sparsity=active_sparsity,
    )


def compute_feasibility_margin(
    mu: np.ndarray,
    context_probs: np.ndarray,
    lambdas: np.ndarray,
) -> float:
    """Compute exact Slater feasibility margin ``gamma*`` (Definition 4.2.5)."""
    mu = np.asarray(mu, dtype=float)
    context_probs = np.asarray(context_probs, dtype=float)
    lambdas = np.asarray(lambdas, dtype=float)
    n_arms, n_contexts = mu.shape
    n_w = n_arms * n_contexts

    c_vec = np.zeros(n_w + 1, dtype=float)
    c_vec[-1] = -1.0

    A_ub = np.zeros((n_arms, n_w + 1), dtype=float)
    for k in range(n_arms):
        A_ub[k, k * n_contexts : (k + 1) * n_contexts] = -(context_probs * mu[k, :])
        A_ub[k, -1] = 1.0
    b_ub = -lambdas

    A_eq = np.zeros((n_contexts, n_w + 1), dtype=float)
    for c in range(n_contexts):
        A_eq[c, c : n_w : n_contexts] = 1.0
    b_eq = np.ones(n_contexts, dtype=float)

    bounds = [(0.0, 1.0)] * n_w + [(0.0, None)]
    res = linprog(
        c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs"
    )
    if not res.success:
        return 0.0
    return float(max(0.0, res.x[-1]))


def verify_kkt_conditions(
    mu: np.ndarray,
    context_probs: np.ndarray,
    lambdas: np.ndarray,
    sol: LPSolution,
    tol: float = 1e-6,
) -> dict[str, object]:
    """Verify KKT optimality and Lemma 4.7.2 conditions for a solved LP."""
    if not sol.feasible or sol.dual_revenue is None or sol.dual_simplex is None:
        raise ValueError("LPSolution must be feasible with extracted dual variables")

    mu = np.asarray(mu, dtype=float)
    context_probs = np.asarray(context_probs, dtype=float)
    lambdas = np.asarray(lambdas, dtype=float)

    alpha = sol.dual_revenue
    nu = sol.dual_simplex
    w = sol.weights

    # Effective weighted score p_c * (1 + alpha_k) * mu_{k,c}
    eff_scores = context_probs[None, :] * (1.0 + alpha[:, None]) * mu
    stationarity_gap = eff_scores - nu[None, :]

    primal_violation = float(np.max(np.maximum(0.0, lambdas - sol.arm_revenues)))
    simplex_error = float(np.max(np.abs(w.sum(axis=0) - 1.0)))
    dual_neg_violation = float(np.max(np.maximum(0.0, -alpha)))
    comp_slack_rev = float(np.max(np.abs(alpha * (sol.arm_revenues - lambdas))))
    comp_slack_active_support = float(np.max(np.abs(w * stationarity_gap)))
    stationarity_upper_viol = float(np.max(np.maximum(0.0, stationarity_gap)))

    dual_obj = float(np.sum(nu) - np.sum(alpha * lambdas))
    duality_gap = abs(dual_obj - sol.objective)

    # Lemma 4.7.2: if w_{k,c} > tol and k is non-saturating (alpha_k <= tol and g_k > lambda_k + tol),
    # then mu_{k,c} must attain max_{k'} mu_{k', c}.
    col_max_mu = np.max(mu, axis=0)
    lemma_max_gap = 0.0
    for k in range(mu.shape[0]):
        if sol.arm_revenues[k] > lambdas[k] + tol:
            for c in range(mu.shape[1]):
                if w[k, c] > tol:
                    lemma_max_gap = max(lemma_max_gap, float(col_max_mu[c] - mu[k, c]))

    passed = (
        primal_violation <= tol
        and simplex_error <= tol
        and dual_neg_violation <= tol
        and comp_slack_rev <= tol
        and comp_slack_active_support <= tol
        and stationarity_upper_viol <= tol
        and duality_gap <= tol
        and lemma_max_gap <= tol
    )
    return {
        "passed": passed,
        "primal_violation": primal_violation,
        "simplex_error": simplex_error,
        "dual_neg_violation": dual_neg_violation,
        "comp_slack_rev": comp_slack_rev,
        "comp_slack_active_support": comp_slack_active_support,
        "stationarity_upper_viol": stationarity_upper_viol,
        "duality_gap": duality_gap,
        "lemma_4_7_2_gap": lemma_max_gap,
        "effective_scores": eff_scores,
        "dual_objective": dual_obj,
    }
