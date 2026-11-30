import numpy as np
from pymoo.core.population import Population

from app.domain.duplicates import HashDuplicateElimination


def test_removes_repeated_rows_inside_and_against_other():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0], [5.0, 6.0]])
    other = Population.new(X=np.array([[5.0, 6.0]]))
    kept = HashDuplicateElimination().do(Population.new(X=X), other)
    assert kept.get("X").tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_memory_stays_linear_for_large_populations():
    X = np.random.default_rng(0).random((60000, 4))
    kept = HashDuplicateElimination().do(Population.new(X=X))
    assert len(kept) == 60000
