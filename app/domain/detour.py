import math

import numpy as np

from app.domain.geometry import length_inside_rects

TOLERANCE_M = 1e-6
MAX_DEPTH = 4


def _inside(a, b, rect) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, a[0] - rect.x0),
        (dx, rect.x1 - a[0]),
        (-dy, a[1] - rect.y0),
        (dy, rect.y1 - a[1]),
    ):
        if abs(p) < 1e-12:
            if q <= 1e-9:
                return 0.0
        elif p < 0.0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
    return max(t1 - t0, 0.0) * math.hypot(dx, dy)


def _corners(rect, width: float, height: float) -> list[tuple[float, float]]:
    ring = [(rect.x0, rect.y0), (rect.x1, rect.y0), (rect.x1, rect.y1), (rect.x0, rect.y1)]
    return [(x, y) if 0.0 <= x <= width and 0.0 <= y <= height else None for x, y in ring]


def _first_hit(a, b, rects):
    best, entry = None, np.inf
    for rect in rects:
        if _inside(a, b, rect) > TOLERANCE_M:
            t = min(
                abs(rect.x0 - a[0]) + abs(rect.y0 - a[1]),
                abs(rect.x1 - a[0]) + abs(rect.y1 - a[1]),
            )
            if t < entry:
                best, entry = rect, t
    return best


def _around(a, b, rect, width: float, height: float):
    ring = _corners(rect, width, height)
    options = []
    for i in range(4):
        if ring[i] is not None:
            options.append([ring[i]])
        j = (i + 1) % 4
        if ring[i] is not None and ring[j] is not None:
            options.append([ring[i], ring[j]])
            options.append([ring[j], ring[i]])
    best, best_len = None, np.inf
    for via in options:
        nodes = [a, *via, b]
        if any(_inside(nodes[k], nodes[k + 1], rect) > TOLERANCE_M for k in range(len(nodes) - 1)):
            continue
        total = sum(
            np.hypot(nodes[k + 1][0] - nodes[k][0], nodes[k + 1][1] - nodes[k][1])
            for k in range(len(nodes) - 1)
        )
        if total < best_len:
            best, best_len = via, total
    return best


def detour_points(a, b, rects, width: float, height: float, depth: int = MAX_DEPTH):
    rect = _first_hit(a, b, rects)
    if rect is None or depth == 0:
        return []
    via = _around(a, b, rect, width, height)
    if via is None:
        return []
    nodes = [a, *via, b]
    points: list[tuple[float, float]] = []
    for k in range(len(nodes) - 1):
        points.extend(detour_points(nodes[k], nodes[k + 1], rects, width, height, depth - 1))
        if k < len(nodes) - 2:
            points.append(nodes[k + 1])
    return points


def expand_route(xy: np.ndarray, h: np.ndarray, v: np.ndarray, rects, width: float, height: float):
    if not rects:
        return xy, h, v
    crossing = length_inside_rects(xy[:-1], xy[1:], rects) > TOLERANCE_M
    if not crossing.any():
        return xy, h, v
    out_xy, out_h, out_v = [xy[0]], [h[0]], []
    for i in range(len(xy) - 1):
        a, b = (float(xy[i, 0]), float(xy[i, 1])), (float(xy[i + 1, 0]), float(xy[i + 1, 1]))
        extra = detour_points(a, b, rects, width, height) if crossing[i] else []
        if extra:
            nodes = np.array([a, *extra, b])
            span = np.concatenate(
                [[0.0], np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))]
            )
            frac = span / span[-1] if span[-1] > 0.0 else np.linspace(0.0, 1.0, len(nodes))
            heights = h[i] + frac * (h[i + 1] - h[i])
            for k in range(1, len(nodes)):
                out_xy.append(nodes[k])
                out_h.append(heights[k])
                out_v.append(v[i])
        else:
            out_xy.append(xy[i + 1])
            out_h.append(h[i + 1])
            out_v.append(v[i])
    return np.array(out_xy), np.array(out_h), np.array(out_v)
