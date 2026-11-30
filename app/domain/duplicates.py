import numpy as np
from pymoo.core.duplicate import DuplicateElimination


class HashDuplicateElimination(DuplicateElimination):
    def _do(self, pop, other, is_duplicate):
        rows = np.ascontiguousarray(self.func(pop))
        if other is None:
            seen: set[bytes] = set()
            for i in range(len(rows)):
                key = rows[i].tobytes()
                if key in seen:
                    is_duplicate[i] = True
                else:
                    seen.add(key)
            return is_duplicate
        others = np.ascontiguousarray(self.func(other))
        known = {others[i].tobytes() for i in range(len(others))}
        for i in range(len(rows)):
            if rows[i].tobytes() in known:
                is_duplicate[i] = True
        return is_duplicate
