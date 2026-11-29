import numpy as np

from app.domain.simulator import Evaluator

SEED_SHARE = 0.2
CANDIDATE_FACTOR = 2
SEPARATION_SLACK = 1.1
MAX_SPEED_BINS = 4


def _grid_shape(n: int, width: float, height: float) -> tuple[int, int]:
    nx = max(1, int(np.ceil(np.sqrt(n * width / height))))
    ny = int(np.ceil(n / nx))
    return nx, ny


def _slot_order(evaluator: Evaluator, rng: np.random.Generator):
    terrain, n = evaluator.terrain, evaluator.params.n_drones
    nx, ny = _grid_shape(n, terrain.width_m, terrain.height_m)
    cell_w, cell_h = terrain.width_m / nx, terrain.height_m / ny
    offset = rng.uniform(0.0, 1.0)
    picks = np.minimum(((np.arange(n) + offset) * (nx * ny / n)).astype(np.int64), nx * ny - 1)
    ix, iy = picks % nx, picks // nx
    x0, y0 = ix * cell_w, iy * cell_h
    cx, cy = x0 + cell_w / 2.0, y0 + cell_h / 2.0
    base = terrain.base
    angle = np.arctan2(cy - base[1], cx - base[0])
    distance = np.hypot(cx - base[0], cy - base[1])
    order = np.lexsort((distance, angle))
    span = float(angle.max() - angle.min()) if n > 1 else 0.0
    return x0[order], y0[order], cell_w, cell_h, float(angle.min()), max(span, 1e-3)


def _candidate(evaluator: Evaluator, rng: np.random.Generator) -> np.ndarray:
    layout, params = evaluator.layout, evaluator.params
    n_drones, n_points = params.n_drones, params.n_points
    gap = max(params.min_separation_m * SEPARATION_SLACK, 1.0)

    type_index = int(rng.integers(len(evaluator.drones)))
    drone = evaluator.drones[type_index]
    tc = rng.integers(len(evaluator.cameras), size=n_drones)

    max_layers = int(max(1, min(n_drones, (drone.h_max - drone.h_min) // gap + 1)))
    n_layers = int(rng.integers(max(1, max_layers // 2), max_layers + 1))
    n_bins = int(rng.integers(1, MAX_SPEED_BINS + 1))
    rank = np.arange(n_drones)
    layer = rank % n_layers
    speed_bin = (rank // n_layers) % n_bins

    if n_layers == 1:
        h_det = np.asarray(evaluator.h_detect_max)[tc]
        heights = np.clip(h_det, drone.h_min, drone.h_max)
    else:
        heights = drone.h_min + layer * (drone.h_max - drone.h_min) / (n_layers - 1)

    ratio = drone.v_max / drone.v_min if drone.v_min > 0.0 else 1.0
    base_speed = drone.v_min * ratio ** ((speed_bin + 0.5) / n_bins)
    speed = np.clip(base_speed * rng.uniform(0.95, 1.05, size=n_drones), drone.v_min, drone.v_max)

    x0, y0, cell_w, cell_h, angle0, span = _slot_order(evaluator, rng)
    margin = min(gap / 2.0, 0.4 * min(cell_w, cell_h))
    xa, xb = x0 + margin, x0 + cell_w - margin
    ya, yb = y0 + margin, y0 + cell_h - margin

    staged = n_points >= 2
    n_cell = n_points - 1 if staged else n_points
    k = np.arange(n_cell)
    lanes = max(1, n_cell // 2)
    lane = np.minimum(k // 2, lanes - 1)
    goes_up = (k % 2 == 0) == (lane % 2 == 0)
    frac_y = np.where(goes_up, 0.0, 1.0)
    frac_x = (lane + 0.5) / lanes

    P = np.empty((1, n_drones, n_points, 3))
    first = 1 if staged else 0
    P[0, :, first:, 0] = xa[:, None] + frac_x[None, :] * (xb - xa)[:, None]
    P[0, :, first:, 1] = ya[:, None] + frac_y[None, :] * (yb - ya)[:, None]
    P[0, :, :, 2] = heights[:, None]
    if staged:
        rank = np.arange(n_drones)
        slot = rank // n_layers
        n_slots = int(slot.max()) + 1
        theta = angle0 + (slot + 0.5) / n_slots * span
        radius = params.base_clearance_m + 10.0
        base = evaluator.terrain.base
        P[0, :, 0, 0] = base[0] + radius * np.cos(theta)
        P[0, :, 0, 1] = base[1] + radius * np.sin(theta)
    V = np.repeat(speed[None, :, None], n_points, axis=2)
    td = np.full((1, n_drones), type_index)
    return layout.encode(P, V, td, tc[None, :])[0]


def seeded_population(evaluator: Evaluator, size: int, seed: int) -> np.ndarray:
    layout = evaluator.layout
    rng = np.random.default_rng(seed + 2)
    X = rng.uniform(layout.xl, layout.xu, size=(size, layout.n_var))
    n_seed = min(size, max(2, int(size * SEED_SHARE)))
    pool = layout.repair(
        np.array([_candidate(evaluator, rng) for _ in range(n_seed * CANDIDATE_FACTOR)])
    )
    _, G = evaluator.evaluate_many(pool)
    violation = np.maximum(G, 0.0).sum(axis=1)
    best = np.argsort(violation, kind="stable")[:n_seed]
    X[:n_seed] = pool[best]
    return layout.repair(X)
