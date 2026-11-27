"""Contextual MAB with Minimum Aggregated Revenue Constraints (MAB-ARC)."""

from .instance import (
    MABARCInstance,
    colab_kkt_instance,
    margin_scaled_instance,
    thesis_greedy_counterexample,
    thesis_non_saturating_instance,
    thesis_saturated_instance,
)
from .lp_oracle import (
    LPSolution,
    compute_feasibility_margin,
    solve_planning_lp,
    solve_planning_lp_cvxpy,
    verify_kkt_conditions,
)
from .policies import (
    ContextFreeOLPPolicy,
    GreedyLPPolicy,
    OLPPolicy,
    OPLPPolicy,
)
from .simulation import BenchmarkResult, EpisodeResult, run_benchmark, run_episode

__all__ = [
    "BenchmarkResult",
    "ContextFreeOLPPolicy",
    "EpisodeResult",
    "GreedyLPPolicy",
    "LPSolution",
    "MABARCInstance",
    "OLPPolicy",
    "OPLPPolicy",
    "colab_kkt_instance",
    "compute_feasibility_margin",
    "margin_scaled_instance",
    "run_benchmark",
    "run_episode",
    "solve_planning_lp",
    "solve_planning_lp_cvxpy",
    "thesis_greedy_counterexample",
    "thesis_non_saturating_instance",
    "thesis_saturated_instance",
    "verify_kkt_conditions",
]
