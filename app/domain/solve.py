import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.termination import get_termination
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from app.domain.duplicates import HashDuplicateElimination
from app.domain.mutation import SeededGaussianMutation
from app.domain.problem import RouteProblem, RouteRepair
from app.domain.seeding import seeded_population
from app.domain.simulator import Evaluator, Interrupted
from app.domain.types import SolverParams

HYPERVOLUME_REFERENCE = 1.1
RELAX_KEEP = 0.1
RELAXABLE = ("min_separation_m", "battery_reserve")


@dataclass
class GenerationStats:
    gen: int
    n_feasible: int
    best_r_de: float | None
    best_t_mission_min: float | None
    best_e_total_wh: float | None
    hypervolume: float | None
    evaluations: int = 0
    elapsed_s: float = 0.0
    n_front: int = 0
    mean_r_de: float | None = None
    mean_t_mission_min: float | None = None
    mean_e_total_wh: float | None = None


@dataclass
class OptimizationResult:
    X: np.ndarray
    F: np.ndarray
    G: np.ndarray
    feasible: np.ndarray
    generations_done: int
    n_feasible: int = 0
    adjustments: dict[str, dict[str, float]] = field(default_factory=dict)
    applied: dict[str, float] = field(default_factory=dict)


class HypervolumeTracker:
    def __init__(self) -> None:
        self.low: np.ndarray | None = None
        self.span: np.ndarray | None = None

    def __call__(self, F: np.ndarray) -> float | None:
        if len(F) == 0:
            return None
        if self.low is None:
            self.low = F.min(axis=0)
            high = F.max(axis=0)
            self.span = np.where(high > self.low, high - self.low, 1.0)
        normalized = (F - self.low) / self.span
        indicator = HV(ref_point=np.full(3, HYPERVOLUME_REFERENCE))
        return float(indicator(normalized))


def _floor2(value: float) -> float:
    return float(np.floor(value * 100.0 + 1e-9) / 100.0)


def relaxed_params(G: np.ndarray, params: SolverParams) -> SolverParams:
    n = params.n_drones
    g_battery, g_camera, g_stop = G[:, :n], G[:, n : 2 * n], G[:, 2 * n : 3 * n]
    g_zone, g_sep = G[:, 3 * n : 4 * n], G[:, 4 * n]
    fixed = (
        np.maximum(g_camera, 0.0).sum(axis=1)
        + np.maximum(g_stop, 0.0).sum(axis=1)
        + np.maximum(g_zone, 0.0).sum(axis=1)
    ) > 0.0
    load = (1.0 + g_battery.max(axis=1)) * (1.0 - params.battery_reserve)
    usable = ~fixed & (load <= 1.0)
    if not usable.any():
        return params

    reserve = np.minimum(params.battery_reserve, 1.0 - load)
    separation = params.min_separation_m
    closest = np.minimum(separation, separation * (1.0 - g_sep))
    cost = (params.battery_reserve - reserve) / max(params.battery_reserve, 1e-9)
    if separation > 0.0:
        cost = cost + (separation - closest) / separation

    candidates = np.flatnonzero(usable)
    keep = max(1, int(np.ceil(RELAX_KEEP * len(candidates))))
    chosen = candidates[np.argsort(cost[candidates], kind="stable")[:keep]]
    return replace(
        params,
        min_separation_m=_floor2(closest[chosen].min()) if separation > 0.0 else separation,
        battery_reserve=_floor2(reserve[chosen].min()),
    )


def _has_feasible(pop) -> bool:
    return bool((np.maximum(pop.get("G"), 0.0).sum(axis=1) <= 0.0).any())


def _relax(algorithm, problem: RouteProblem, evaluator: Evaluator) -> None:
    pop = algorithm.pop
    new = relaxed_params(pop.get("G"), evaluator.params)
    if new == evaluator.params:
        return
    evaluator.params = new
    algorithm.evaluator.eval(problem, pop, skip_already_evaluated=False)
    algorithm.pop = algorithm.survival.do(problem, pop, n_survive=len(pop), algorithm=algorithm)


def _final(pop, requested: SolverParams, evaluator: Evaluator, generations: int):
    X, F, G = pop.get("X"), pop.get("F"), pop.get("G")
    violation = np.maximum(G, 0.0).sum(axis=1)
    feasible = violation <= 0.0
    if feasible.any():
        pool = np.flatnonzero(feasible)
    else:
        pool = np.flatnonzero(violation <= violation.min() + 1e-12)
    pool = pool[NonDominatedSorting().do(F[pool], only_non_dominated_front=True)]
    applied = {name: float(getattr(evaluator.params, name)) for name in RELAXABLE}
    adjustments = {
        name: {"requested": float(getattr(requested, name)), "applied": applied[name]}
        for name in RELAXABLE
        if applied[name] != float(getattr(requested, name))
    }
    return OptimizationResult(
        X=X[pool],
        F=F[pool],
        G=G[pool],
        feasible=np.full(len(pool), bool(feasible.any())),
        generations_done=generations,
        n_feasible=int(feasible.sum()),
        adjustments=adjustments,
        applied=applied,
    )


def optimize(
    evaluator: Evaluator,
    on_generation: Callable[[GenerationStats], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> OptimizationResult | None:
    requested = evaluator.params
    params = requested
    problem = RouteProblem(evaluator)
    try:
        initial = seeded_population(evaluator, params.population_size, params.seed)
        algorithm = NSGA2(
            pop_size=params.population_size,
            sampling=initial,
            crossover=SBX(prob=params.crossover_prob, eta=params.crossover_eta),
            mutation=SeededGaussianMutation(sigma=params.mutation_sigma),
            repair=RouteRepair(evaluator),
            eliminate_duplicates=HashDuplicateElimination(),
        )
        algorithm.setup(
            problem,
            termination=get_termination("n_gen", params.generations),
            seed=params.seed,
            verbose=False,
        )
        tracker = HypervolumeTracker()
        started = time.perf_counter()
        check_gen = max(1, params.generations // 2)
        while algorithm.has_next():
            algorithm.next()
            if algorithm.n_gen - 1 == check_gen and not _has_feasible(algorithm.pop):
                _relax(algorithm, problem, evaluator)
            if on_generation is not None:
                on_generation(_stats(algorithm, tracker, time.perf_counter() - started))
            if should_stop is not None and should_stop():
                return None
        if not _has_feasible(algorithm.pop):
            _relax(algorithm, problem, evaluator)
    except Interrupted:
        return None
    return _final(algorithm.pop, requested, evaluator, algorithm.n_gen - 1)


def _stats(algorithm, tracker: HypervolumeTracker, elapsed_s: float) -> GenerationStats:
    pop = algorithm.pop
    gen = algorithm.n_gen - 1
    evaluations = int(algorithm.evaluator.n_eval)
    feasible = pop.get("FEAS")[:, 0]
    F = pop.get("F")[feasible]
    if len(F) == 0:
        return GenerationStats(gen, 0, None, None, None, None, evaluations, elapsed_s, 0)
    rank = pop.get("rank")[feasible]
    return GenerationStats(
        gen=gen,
        n_feasible=int(feasible.sum()),
        best_r_de=float(-F[:, 0].min()),
        best_t_mission_min=float(F[:, 1].min()),
        best_e_total_wh=float(F[:, 2].min()),
        hypervolume=tracker(F),
        evaluations=evaluations,
        elapsed_s=elapsed_s,
        n_front=int((rank == 0).sum()),
        mean_r_de=float(-F[:, 0].mean()),
        mean_t_mission_min=float(F[:, 1].mean()),
        mean_e_total_wh=float(F[:, 2].mean()),
    )
