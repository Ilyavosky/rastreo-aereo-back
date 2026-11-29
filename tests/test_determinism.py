import pytest

from app.application.runs_service import load_inputs
from app.domain.simulator import Evaluator
from app.domain.solve import optimize
from app.infrastructure.models import Run
from tests.payloads import CAMERA, DRONE, PERSON, SCENARIO, THERMAL


@pytest.fixture
def inputs(client, session_factory, monkeypatch):
    from app.main import app

    monkeypatch.setattr(app.state.dispatcher, "submit", lambda run_id: None)
    drone = client.post("/drones", json=DRONE).json()["id"]
    cameras = [client.post("/cameras", json=body).json()["id"] for body in (CAMERA, THERMAL)]
    person = client.post("/persons", json=PERSON).json()["id"]
    scenario = client.post("/scenarios", json=SCENARIO).json()["id"]
    body = dict(
        scenario_id=scenario,
        person_id=person,
        drone_ids=[drone],
        camera_ids=cameras,
        n_drones=3,
        n_points=8,
        population_size=40,
        generations=15,
        seed=7,
        mutation_sigma=0.2,
    )
    run_id = client.post("/runs", json=body).json()["id"]
    with session_factory() as session:
        return load_inputs(session.get(Run, run_id))


def trace(inputs):
    rows = []
    result = optimize(
        Evaluator(*inputs),
        lambda s: rows.append(
            (s.best_r_de, s.best_t_mission_min, s.best_e_total_wh, s.hypervolume)
        ),
    )
    return rows, result.F.tolist()


def test_same_seed_gives_identical_runs(inputs):
    first = trace(inputs)
    for _ in range(3):
        assert trace(inputs) == first
