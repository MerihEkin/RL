import numpy as np

class Environment:
    def __init__(self, nr_of_bandits, rng_min=-10.0, rng_max=10.0, rng=None):
        self._nr_of_bandits = nr_of_bandits
        self._rng = rng or np.random.default_rng()

        while True:
            self._means = self._rng.random(self._nr_of_bandits)
            self._covs = self._rng.random(self._nr_of_bandits) * 0.2 + 0.05
            self._means = self._means * (rng_max - rng_min) + rng_min

            max_value = np.max(self._means)
            max_indices = np.where(self._means == max_value)[0]
            if len(max_indices) == 1:
                self._optimal_action_id = max_indices[0]
                break

    def observe(self, action_id: int) -> float:
        assert 0 <= action_id < self._nr_of_bandits, "Invalid action_id"
        return self._rng.normal(self._means[action_id], self._covs[action_id])

    def get_optimal_action_id(self) -> int:
        return self._optimal_action_id
