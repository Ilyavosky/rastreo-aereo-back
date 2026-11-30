import numpy as np
import pytest

from app.domain.geometry import length_inside_rects
from app.domain.simulator import Evaluator
from app.domain.terrain import build_terrain
from app.domain.types import Rect
from tests import test_simulator as base
from tests.payloads import CAMERA, DRONE, PERSON, SCENARIO

ZONE = Rect(40, 40, 60, 60)


def evaluator_with_zone():
    config = {**base.CONFIG, "forbidden_zones": [dict(x0=40, y0=40, x1=60, y1=60)]}
    evaluator = base.make_evaluator(n_points=2)
    return Evaluator(
        build_terrain(config, base.VISIBILITY),
        evaluator.drones,
        evaluator.cameras,
        evaluator.person,
        evaluator.params,
    )


def test_length_inside_rect_for_crossing_touching_and_outside_segments():
    a = np.array([[0.0, 50.0], [40.0, 0.0], [0.0, 0.0], [45.0, 45.0]])
    b = np.array([[100.0, 50.0], [40.0, 100.0], [30.0, 30.0], [55.0, 45.0]])
    inside = length_inside_rects(a, b, [ZONE])
    assert inside[0] == pytest.approx(20.0)
    assert inside[1] == pytest.approx(0.0)
    assert inside[2] == pytest.approx(0.0)
    assert inside[3] == pytest.approx(10.0)


def legs_of(evaluator, x):
    metrics = evaluator.evaluate(x, record=True)
    legs = metrics.drones[0].legs
    return metrics, np.array([[m["x0"], m["y0"], m["x1"], m["y1"]] for m in legs])


def test_route_crossing_a_forbidden_zone_is_detoured_around_it():
    evaluator = evaluator_with_zone()
    x = base.encode(evaluator, [[0, 50, 10], [100, 50, 10]], [5, 5])
    metrics, legs = legs_of(evaluator, x)
    assert metrics.feasible
    assert metrics.g[3] < 0
    assert length_inside_rects(legs[:, :2], legs[:, 2:], [ZONE]).sum() < 1e-6
    straight = base.make_evaluator(n_points=2)
    assert metrics.drones[0].distance_m > straight.evaluate(x).drones[0].distance_m


def test_detour_goes_through_corners_and_keeps_continuity():
    evaluator = evaluator_with_zone()
    x = base.encode(evaluator, [[0, 50, 10], [100, 50, 10]], [5, 5])
    _, legs = legs_of(evaluator, x)
    assert len(legs) > 3
    assert np.allclose(legs[:-1, 2:], legs[1:, :2])


def test_two_zones_in_a_row_are_both_avoided():
    config = {
        **base.CONFIG,
        "forbidden_zones": [dict(x0=20, y0=40, x1=35, y1=60), dict(x0=60, y0=40, x1=80, y1=60)],
    }
    seed = base.make_evaluator(n_points=2)
    evaluator = Evaluator(
        build_terrain(config, base.VISIBILITY), seed.drones, seed.cameras, seed.person, seed.params
    )
    x = base.encode(evaluator, [[0, 50, 10], [100, 50, 10]], [5, 5])
    metrics, legs = legs_of(evaluator, x)
    rects = [Rect(20, 40, 35, 60), Rect(60, 40, 80, 60)]
    assert length_inside_rects(legs[:, :2], legs[:, 2:], rects).sum() < 1e-6
    assert metrics.g[3] < 0


def test_unavoidable_zone_keeps_the_constraint_violated():
    config = {**base.CONFIG, "forbidden_zones": [dict(x0=-10, y0=30, x1=110, y1=70)]}
    seed = base.make_evaluator(n_points=2)
    evaluator = Evaluator(
        build_terrain(config, base.VISIBILITY), seed.drones, seed.cameras, seed.person, seed.params
    )
    x = base.encode(evaluator, [[0, 50, 10], [100, 50, 10]], [5, 5])
    metrics = evaluator.evaluate(x)
    assert metrics.g[3] > 0
    assert not metrics.feasible


def test_route_around_the_zone_is_feasible():
    evaluator = evaluator_with_zone()
    x = base.encode(evaluator, [[0, 20, 10], [100, 20, 10]], [5, 5])
    metrics = evaluator.evaluate(x)
    assert metrics.g[3] < 0
    assert metrics.feasible


def test_route_along_the_zone_edge_is_allowed():
    evaluator = evaluator_with_zone()
    x = base.encode(evaluator, [[40, 0, 10], [40, 100, 10]], [5, 5])
    assert evaluator.evaluate(x).g[3] < 0


@pytest.fixture
def zone_body(client):
    drone = client.post("/drones", json=DRONE).json()["id"]
    cameras = [client.post("/cameras", json=CAMERA).json()["id"]]
    person = client.post("/persons", json=PERSON).json()["id"]
    config = {**SCENARIO["config"], "forbidden_zones": [dict(x0=150, y0=150, x1=250, y1=250)]}
    scenario = client.post("/scenarios", json={**SCENARIO, "config": config}).json()["id"]
    return dict(
        scenario_id=scenario,
        person_id=person,
        drone_ids=[drone],
        camera_ids=cameras,
        n_drones=2,
        n_points=6,
        population_size=60,
        generations=20,
        seed=3,
        random_baseline_factor=0.2,
    )


def test_optimized_routes_never_cross_forbidden_zones(client, zone_body):
    run_id = client.post("/runs", json=zone_body).json()["id"]
    assert client.get(f"/runs/{run_id}").json()["status"] == "completed"
    results = client.get(f"/runs/{run_id}/results").json()
    assert results["feasible"] is True
    for profile in results["profiles"].values():
        maneuvers = client.get(f"/runs/{run_id}/solutions/{profile['id']}/maneuvers").json()
        legs = np.array([[m["x0"], m["y0"], m["x1"], m["y1"]] for m in maneuvers])
        inside = length_inside_rects(legs[:, :2], legs[:, 2:], [Rect(150, 150, 250, 250)])
        assert inside.sum() < 1e-6
