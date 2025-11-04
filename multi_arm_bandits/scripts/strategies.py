import numpy as np

class EpsilonGreedy:
    def __init__(self, 
                 nr_of_bandits: int,
                 epsilon: float, 
                 initial_rewards: float = 0.0,
                 alpha: float = -1.0,
                 rng: np.random.Generator = None):
        
        assert alpha == -1.0 or alpha > 1e-8, "Alpha must be -1.0 (sample average) or a small positive value"
        assert 0.0 <= epsilon <= 1.0, "Epsilon must be between 0 and 1"

        self._nr_of_bandits = nr_of_bandits
        self._epsilon = epsilon
        self._alpha = alpha
        self._predicted_means = np.full(nr_of_bandits, initial_rewards)
        self._total_counts = np.zeros(nr_of_bandits)
        self._rng = rng or np.random.default_rng()

    def control_action(self) -> int:
        if self._rng.uniform(0.0, 1.0) < self._epsilon:
            return self._rng.integers(0, self._nr_of_bandits)
        else:
            return self.optimal_control_action()

    def update(self, action_id: int, reward: float):
        self._total_counts[action_id] += 1
        q = self._predicted_means[action_id]
        multiplier = (1 / self._total_counts[action_id]) if self._alpha == -1.0 else self._alpha
        self._predicted_means[action_id] = q + multiplier * (reward - q)

    def optimal_control_action(self) -> int:
        max_value = np.max(self._predicted_means)
        max_indices = np.where(self._predicted_means == max_value)[0]
        return self._rng.choice(max_indices)
