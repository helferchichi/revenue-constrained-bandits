"""Unit tests for MAB-ARC planning LP, KKT optimality, and online policies."""

import numpy as np

from mab_arc import (
    ContextFreeOLPPolicy,
    GreedyLPPolicy,
    OLPPolicy,
    OPLPPolicy,
    colab_kkt_instance,
    compute_feasibility_margin,
    margin_scaled_instance,
    run_benchmark,
    solve_planning_lp,
    solve_planning_lp_cvxpy,
    thesis_greedy_counterexample,
    thesis_non_saturating_instance,
    thesis_saturated_instance,
    verify_kkt_conditions,
)


def test_colab_kkt_duals_and_cross_solver_agreement() -> None:
    inst = colab_kkt_instance(normalize_probs=False)
    sol_highs = solve_planning_lp(inst.mu, inst.mu, inst.context_probs, inst.lambdas)
    sol_cvx = solve_planning_lp_cvxpy(inst.mu, inst.mu, inst.context_probs, inst.lambdas)

    assert sol_highs.feasible and sol_cvx.feasible
    assert np.isclose(sol_highs.objective, 5.625, atol=1e-6)
    assert np.isclose(sol_cvx.objective, 5.625, atol=1e-5)
    assert np.allclose(sol_highs.dual_revenue, np.array([2.0, 3.0, 0.0]), atol=1e-5)
    assert np.allclose(sol_cvx.dual_revenue, np.array([2.0, 3.0, 0.0]), atol=1e-4)

    expected_simplex = np.array([3.0, 3.0, 3.0, 2.0, 2.0, 2.0, 2.0])
    assert np.allclose(sol_highs.dual_simplex, expected_simplex, atol=1e-5)
    assert np.allclose(sol_cvx.dual_simplex, expected_simplex, atol=1e-4)

    kkt = verify_kkt_conditions(inst.mu, inst.context_probs, inst.lambdas, sol_highs)
    assert kkt["passed"]


def test_thesis_table_instances_and_margins() -> None:
    sat = thesis_saturated_instance()
    sol_sat = solve_planning_lp(sat.mu, sat.mu, sat.context_probs, sat.lambdas)
    expected_w_sat = np.array(
        [[1.0, 0.5, 0.5], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]], dtype=float
    )
    assert sol_sat.feasible
    assert np.allclose(sol_sat.weights, expected_w_sat, atol=1e-6)
    assert sol_sat.active_arms == (1, 2)
    assert verify_kkt_conditions(sat.mu, sat.context_probs, sat.lambdas, sol_sat)["passed"]
    assert np.isclose(compute_feasibility_margin(sat.mu, sat.context_probs, sat.lambdas), 0.25)

    nonsat = thesis_non_saturating_instance()
    sol_nonsat = solve_planning_lp(
        nonsat.mu, nonsat.mu, nonsat.context_probs, nonsat.lambdas
    )
    assert sol_nonsat.feasible
    assert np.allclose(sol_nonsat.weights, np.eye(3), atol=1e-6)
    assert sol_nonsat.active_arms == ()
    assert verify_kkt_conditions(
        nonsat.mu, nonsat.context_probs, nonsat.lambdas, sol_nonsat
    )["passed"]

    for target in (0.05, 0.25):
        scaled = margin_scaled_instance(target)
        assert np.isclose(
            compute_feasibility_margin(scaled.mu, scaled.context_probs, scaled.lambdas),
            target,
            atol=1e-6,
        )


def test_olp_oplp_pareto_tradeoff_and_determinism() -> None:
    inst = thesis_saturated_instance()
    factories = {
        "OLP": lambda i, s: OLPPolicy(i, seed=s),
        "OPLP": lambda i, s: OPLPPolicy(i, seed=s),
        "Context-Free": lambda i, s: ContextFreeOLPPolicy(i, seed=s),
    }
    res1 = run_benchmark(inst, factories, horizon=600, n_runs=2, base_seed=42)
    res2 = run_benchmark(inst, factories, horizon=600, n_runs=2, base_seed=42)

    assert np.allclose(res1["OLP"].regret_mean, res2["OLP"].regret_mean)
    assert np.allclose(res1["OPLP"].violation_mean, res2["OPLP"].violation_mean)

    # OLP achieves lower regret than OPLP, whereas OPLP incurs lower constraint violation
    assert res1["OLP"].regret_mean[-1] < res1["OPLP"].regret_mean[-1]
    assert res1["OPLP"].violation_mean[-1] < res1["OLP"].violation_mean[-1]


def test_greedy_smoke_on_counterexample() -> None:
    inst = thesis_greedy_counterexample()
    factories = {
        "OLP": lambda i, s: OLPPolicy(i, seed=s),
        "Greedy": lambda i, s: GreedyLPPolicy(i, seed=s),
    }
    res = run_benchmark(inst, factories, horizon=400, n_runs=3, base_seed=7)
    assert res["OLP"].regret_mean.shape == (400,)
    assert res["Greedy"].violation_mean.shape == (400,)
