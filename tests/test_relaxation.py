import pytest

from tests.payloads import CAMERA, DRONE, PERSON, SCENARIO, THERMAL


@pytest.fixture
def base_body(client):
    drone = client.post("/drones", json=DRONE).json()["id"]
    cameras = [client.post("/cameras", json=body).json()["id"] for body in (CAMERA, THERMAL)]
    person = client.post("/persons", json=PERSON).json()["id"]
    scenario = client.post("/scenarios", json=SCENARIO).json()["id"]
    return dict(
        scenario_id=scenario,
        person_id=person,
        drone_ids=[drone],
        camera_ids=cameras,
        n_drones=3,
        n_points=6,
        population_size=30,
        generations=6,
        seed=3,
        mutation_sigma=0.2,
        random_baseline_factor=0.2,
    )


def finished(client, body):
    run_id = client.post("/runs", json=body).json()["id"]
    run = client.get(f"/runs/{run_id}").json()
    assert run["status"] == "completed", run["error"]
    return run_id, run, client.get(f"/runs/{run_id}/results").json()


def test_impossible_separation_is_relaxed_to_the_closest_feasible(client, base_body):
    _, run, results = finished(client, {**base_body, "min_separation_m": 900.0})
    assert results["feasible"] is True
    adjustment = results["adjustments"]["min_separation_m"]
    assert adjustment["requested"] == 900.0
    assert 0.0 < adjustment["applied"] < 900.0
    assert run["params"]["min_separation_m"] == adjustment["applied"]
    assert {"best_detection", "lowest_consumption", "balanced"} <= set(results["profiles"])
    assert all(p["feasible"] for p in results["profiles"].values())


def test_zero_separation_disables_the_constraint(client, base_body):
    _, _, results = finished(client, {**base_body, "min_separation_m": 0})
    assert results["feasible"] is True
    assert results["adjustments"] == {}


def test_achievable_values_are_not_adjusted(client, base_body):
    _, _, results = finished(client, {**base_body, "min_separation_m": 1.0})
    assert results["feasible"] is True
    assert results["adjustments"] == {}


def test_best_effort_profiles_exist_even_when_nothing_is_feasible(client, base_body):
    camera = client.post("/cameras", json={**CAMERA, "name": "Sin batería", "battery_wh": 0.001})
    body = {**base_body, "camera_ids": [camera.json()["id"]]}
    _, _, results = finished(client, body)
    assert results["feasible"] is False
    assert "balanced" in results["profiles"]
    assert not results["profiles"]["balanced"]["feasible"]


def test_many_drones_find_feasible_routes_with_default_separation(client, base_body):
    body = {**base_body, "n_drones": 12, "population_size": 30, "generations": 3}
    body.pop("min_separation_m", None)
    _, _, results = finished(client, body)
    assert results["feasible"] is True
    assert results["adjustments"] == {}
