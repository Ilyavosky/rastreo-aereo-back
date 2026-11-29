import numpy as np
from pymoo.core.variable import get
from pymoo.operators.mutation.gauss import GaussianMutation
from pymoo.operators.repair.bounds_repair import repair_random_init


class SeededGaussianMutation(GaussianMutation):
    def _do(self, problem, X, random_state=None, **kwargs):
        X = X.astype(float)
        sigma = get(self.sigma, size=len(X))
        prob_var = self.get_prob_var(problem, size=len(X))

        mutate = random_state.random(X.shape) < prob_var[:, None]
        low = np.broadcast_to(problem.xl, X.shape)[mutate]
        high = np.broadcast_to(problem.xu, X.shape)[mutate]
        scale = np.broadcast_to(sigma[:, None], X.shape)[mutate]

        mutated = X.copy()
        mutated[mutate] = random_state.normal(X[mutate], scale * (high - low))
        return repair_random_init(mutated, X, problem.xl, problem.xu, random_state=random_state)
