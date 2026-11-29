import multiprocessing
import time
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import UTC, datetime
from functools import partial
from typing import Protocol

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.application.runs_service import load_inputs
from app.config import settings
from app.domain.baselines import grid_solution, random_front
from app.domain.profiles import select_profiles
from app.domain.simulator import Evaluator, Interrupted
from app.domain.solution import describe_solution
from app.domain.solve import GenerationStats, optimize
from app.infrastructure.db import SessionLocal
from app.infrastructure.models import Generation, Maneuver, Run, Solution

SEARCH_PROGRESS_SHARE = 0.9
WORKER_LOST_MESSAGE = (
    "El proceso de cálculo terminó de forma inesperada, probablemente por falta de memoria"
)


class Dispatcher(Protocol):
    def submit(self, run_id: int) -> None: ...

    def shutdown(self) -> None: ...


def _now() -> datetime:
    return datetime.now(UTC)


def _human_bytes(amount: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB", "ZiB"):
        if amount < 1024:
            return f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{amount:.1f} YiB"


def _failure_message(exc: Exception, params: dict) -> str:
    if isinstance(exc, MemoryError):
        genes = params["n_drones"] * params["n_points"] * 4 + 2 * params["n_drones"]
        need = genes * params["population_size"] * 8
        return (
            f"Memoria insuficiente: la población necesita cerca de {_human_bytes(need)} "
            f"({params['population_size']} individuos de {genes} genes de 8 bytes cada uno)"
        )
    return f"{type(exc).__name__}: {exc}"[:2000]


def run_job(run_id: int, session_factory: Callable[[], Session]) -> None:
    with session_factory() as session:
        run = session.get(Run, run_id)
        if run is None or run.status != "queued":
            return
        run.status = "running"
        run.started_at = _now()
        session.commit()
        try:
            _execute(session, run)
        except Exception as exc:
            session.rollback()
            run = session.get(Run, run_id)
            run.status = "failed"
            run.error = _failure_message(exc, run.params)
            run.finished_at = _now()
            session.commit()


def _execute(session: Session, run: Run) -> None:
    terrain, drones, cameras, person, params = load_inputs(run)
    evaluator = Evaluator(terrain, drones, cameras, person, params)

    def on_generation(stats: GenerationStats) -> None:
        session.add(
            Generation(
                run_id=run.id,
                gen=stats.gen,
                n_feasible=stats.n_feasible,
                best_r_de=stats.best_r_de,
                best_t_mission_min=stats.best_t_mission_min,
                best_e_total_wh=stats.best_e_total_wh,
                hypervolume=stats.hypervolume,
                evaluations=stats.evaluations,
                elapsed_s=stats.elapsed_s,
                n_front=stats.n_front,
                mean_r_de=stats.mean_r_de,
                mean_t_mission_min=stats.mean_t_mission_min,
                mean_e_total_wh=stats.mean_e_total_wh,
            )
        )
        run.progress = SEARCH_PROGRESS_SHARE * stats.gen / params.generations
        session.commit()

    started = time.monotonic()
    last_poll = started
    reason: str | None = None

    def should_stop() -> bool:
        nonlocal last_poll, reason
        now = time.monotonic()
        limit = settings.run_timeout_s
        if limit is not None and now - started > limit:
            reason = "timeout"
            return True
        if now - last_poll < settings.cancel_poll_s:
            return False
        last_poll = now
        if session.scalar(select(Run.cancel_requested).where(Run.id == run.id)):
            reason = "cancel"
            return True
        return False

    evaluator.interrupt = should_stop
    try:
        result = optimize(evaluator, on_generation, should_stop)
        if result is not None:
            _persist(session, run, evaluator, result)
    except Interrupted:
        result = None
    if result is None:
        session.rollback()
        run = session.get(Run, run.id)
        if reason == "timeout":
            run.status = "failed"
            run.error = f"Se superó el tiempo máximo de la corrida ({settings.run_timeout_s:g} s)"
        else:
            run.status = "cancelled"
        run.finished_at = _now()
        session.commit()
        return

    run.status = "completed"
    run.progress = 1.0
    run.finished_at = _now()
    session.commit()


def _solution(run_id: int, profile: str, evaluator: Evaluator, x) -> Solution:
    metrics, route = describe_solution(evaluator, x)
    maneuvers = [Maneuver(**leg) for report in metrics.drones for leg in report.legs]
    return Solution(
        run_id=run_id,
        profile=profile,
        feasible=metrics.feasible,
        constraint_violation=metrics.constraint_violation,
        r_de=metrics.r_de,
        t_mission_min=metrics.t_mission_min,
        e_total_wh=metrics.e_total_wh,
        area_explored_pct=metrics.area_explored_pct,
        area_detected_pct=metrics.area_detected_pct,
        chromosome=[float(v) for v in x],
        route=route,
        maneuvers=maneuvers,
    )


def _compact_solution(run_id: int, profile: str, evaluator: Evaluator, x) -> Solution:
    metrics = evaluator.evaluate(x)
    return Solution(
        run_id=run_id,
        profile=profile,
        feasible=metrics.feasible,
        constraint_violation=metrics.constraint_violation,
        r_de=metrics.r_de,
        t_mission_min=metrics.t_mission_min,
        e_total_wh=metrics.e_total_wh,
        area_explored_pct=metrics.area_explored_pct,
        area_detected_pct=metrics.area_detected_pct,
        chromosome=[],
        route={},
    )


def _front_sample(F: np.ndarray, limit: int, keep: list[int]) -> list[int]:
    if len(F) <= limit:
        return list(range(len(F)))
    order = np.argsort(F[:, 0])
    spread = order[np.linspace(0, len(F) - 1, limit).astype(int)]
    return sorted(set(spread.tolist()) | set(keep))


def _persist(session: Session, run: Run, evaluator: Evaluator, result) -> None:
    compact = bool(run.params.get("compact"))
    build = _compact_solution if compact else _solution
    X, F = result.X, result.F
    profiles = select_profiles(F)
    run.params = {
        **run.params,
        **result.applied,
        "adjustments": result.adjustments,
        "feasible": bool(result.feasible.any()),
        "n_feasible_final": result.n_feasible,
    }

    if compact:
        shown = _front_sample(F, settings.compact_max_pareto, list(profiles.values()))
    else:
        shown = range(len(X))
    for i in shown:
        session.add(build(run.id, "pareto", evaluator, X[i]))
    for name, index in profiles.items():
        session.add(build(run.id, name, evaluator, X[index]))

    session.add(build(run.id, "grid", evaluator, grid_solution(evaluator)))

    if evaluator.params.random_baseline_evals > 0:
        random_x, random_f = random_front(
            evaluator, evaluator.params.random_baseline_evals, evaluator.params.seed + 1
        )
        for name, index in select_profiles(random_f).items():
            session.add(build(run.id, f"random_{name}", evaluator, random_x[index]))
    session.commit()


def execute_run(run_id: int) -> None:
    run_job(run_id, SessionLocal)


def mark_failed(
    run_id: int, message: str, session_factory: Callable[[], Session] = SessionLocal
) -> None:
    with session_factory() as session:
        run = session.get(Run, run_id)
        if run is not None and run.status in ("queued", "running"):
            run.status = "failed"
            run.error = message
            run.finished_at = _now()
            session.commit()


class ProcessDispatcher:
    def __init__(self, workers: int) -> None:
        self._workers = workers
        self._pool: ProcessPoolExecutor | None = None

    def submit(self, run_id: int) -> None:
        for _ in range(2):
            if self._pool is None:
                self._pool = ProcessPoolExecutor(
                    max_workers=self._workers, mp_context=multiprocessing.get_context("spawn")
                )
            pool = self._pool
            try:
                future = pool.submit(execute_run, run_id)
            except BrokenProcessPool:
                self._discard(pool)
                continue
            future.add_done_callback(partial(self._on_done, pool, run_id))
            return
        mark_failed(run_id, WORKER_LOST_MESSAGE)

    def _discard(self, pool: ProcessPoolExecutor) -> None:
        if self._pool is pool:
            self._pool = None

    def _on_done(self, pool: ProcessPoolExecutor, run_id: int, future: Future) -> None:
        if future.cancelled() or future.exception() is None:
            return
        if isinstance(future.exception(), BrokenProcessPool):
            self._discard(pool)
        mark_failed(run_id, WORKER_LOST_MESSAGE)

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)


class InlineDispatcher:
    def __init__(self, session_factory: Callable[[], Session]) -> None:
        self._session_factory = session_factory

    def submit(self, run_id: int) -> None:
        run_job(run_id, self._session_factory)

    def shutdown(self) -> None:
        return None
