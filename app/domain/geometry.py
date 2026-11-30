import numpy as np


def half_fov_tan(fov_deg: float) -> float:
    return float(np.tan(np.radians(fov_deg) / 2.0))


def swath_width(height, fov_deg: float):
    return 2.0 * height * half_fov_tan(fov_deg)


def ground_resolution(height, fov_deg: float, n_px_width: int):
    return swath_width(height, fov_deg) / n_px_width


def max_detection_height(res_max: float, fov_deg: float, n_px_width: int) -> float:
    return res_max * n_px_width / (2.0 * half_fov_tan(fov_deg))


def closest_on_segments(points: np.ndarray, a: np.ndarray, b: np.ndarray):
    ab = b - a
    denom = np.einsum("sk,sk->s", ab, ab)
    ap = points[None, :, :] - a[:, None, :]
    num = np.einsum("snk,sk->sn", ap, ab)
    positive = denom > 0
    safe = np.where(positive, denom, 1.0)
    t = np.where(positive[:, None], num / safe[:, None], 0.0)
    t = np.clip(t, 0.0, 1.0)
    closest = a[:, None, :] + t[:, :, None] * ab[:, None, :]
    dist = np.linalg.norm(points[None, :, :] - closest, axis=2)
    return t, dist


def length_inside_rects(a: np.ndarray, b: np.ndarray, rects) -> np.ndarray:
    inside = np.zeros(len(a))
    ab = b - a
    length = np.linalg.norm(ab, axis=1)
    for rect in rects:
        t0 = np.zeros(len(a))
        t1 = np.ones(len(a))
        possible = np.ones(len(a), dtype=bool)
        bounds = (
            (-ab[:, 0], a[:, 0] - rect.x0),
            (ab[:, 0], rect.x1 - a[:, 0]),
            (-ab[:, 1], a[:, 1] - rect.y0),
            (ab[:, 1], rect.y1 - a[:, 1]),
        )
        for p, q in bounds:
            parallel = np.abs(p) < 1e-12
            possible &= ~(parallel & (q <= 1e-9))
            safe = np.where(parallel, 1.0, p)
            r = q / safe
            t0 = np.where(~parallel & (p < 0), np.maximum(t0, r), t0)
            t1 = np.where(~parallel & (p > 0), np.minimum(t1, r), t1)
        inside += np.where(possible, np.maximum(t1 - t0, 0.0), 0.0) * length
    return inside
