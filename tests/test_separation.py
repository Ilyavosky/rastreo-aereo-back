import numpy as np
import pytest

from app.domain.simulator import Evaluator


def brute_force(evaluator, node_times, node_xy, node_alt):
    params = evaluator.params
    t_max = max(times[-1] for times in node_times)
    n_samples = int(min(t_max / params.separation_sampling_s + 2, params.separation_max_samples))
    grid = np.linspace(0.0, t_max, max(n_samples, 2))
    base = evaluator.terrain.base
    positions, away = [], []
    for times, xy, alt in zip(node_times, node_xy, node_alt, strict=True):
        px = np.interp(grid, times, xy[:, 0])
        py = np.interp(grid, times, xy[:, 1])
        pz = np.interp(grid, times, alt)
        positions.append(np.stack([px, py, pz], axis=1))
        away.append(np.hypot(px - base[0], py - base[1]) > params.base_clearance_m)
    closest = np.inf
    for i in range(params.n_drones):
        for j in range(i + 1, params.n_drones):
            valid = away[i] & away[j]
            if valid.any():
                gap = np.linalg.norm(positions[i] - positions[j], axis=1)[valid].min()
                closest = min(closest, float(gap))
    if not np.isfinite(closest):
        return -1.0
    return (params.min_separation_m - closest) / params.min_separation_m


@pytest.mark.parametrize("n_drones", [2, 7, 30, 60, 150])
def test_separation_matches_pairwise_search(n_drones):
    rng = np.random.default_rng(n_drones)
    evaluator = Evaluator.__new__(Evaluator)

    class Params:
        pass

    params = Params()
    params.n_drones = n_drones
    params.min_separation_m = 10.0
    params.separation_sampling_s = 1.0
    params.separation_max_samples = 400
    params.base_clearance_m = 5.0
    evaluator.params = params

    class Terrain:
        base = (50.0, 50.0)

    evaluator.terrain = Terrain()
    node_times = [np.cumsum(rng.uniform(5, 30, 6)) for _ in range(n_drones)]
    node_times = [np.concatenate([[0.0], t]) for t in node_times]
    node_xy = [rng.uniform(0, 400, (7, 2)) for _ in range(n_drones)]
    node_alt = [rng.uniform(15, 60, 7) for _ in range(n_drones)]

    expected = brute_force(evaluator, node_times, node_xy, node_alt)
    actual = evaluator._separation(node_times, node_xy, node_alt)
    assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12)
