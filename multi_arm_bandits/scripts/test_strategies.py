from environment import Environment
from strategies import EpsilonGreedy

import matplotlib.pyplot as plt
import numpy as np

N = 1000
nr_of_bandits = 10
rng_min = -2.0
rng_max = 2.0

# Test for different epsilon values
epsilons = [0.0, 0.1, 0.25]
colors = ['red', 'blue', 'green']

plt.figure(figsize=(8, 5))
for i, eps in enumerate(epsilons):
    # Use a different seed per experiment for reproducibility
    env_rng = np.random.default_rng(seed=100 + i)
    agent_rng = np.random.default_rng(seed=200 + i)

    env = Environment(nr_of_bandits, rng_min, rng_max, rng=env_rng)
    agent = EpsilonGreedy(nr_of_bandits, epsilon=eps, alpha=-1.0, rng=agent_rng)

    rewards = []
    total_reward = 0
    for t in range(N):
        action = agent.control_action()
        reward = env.observe(action)
        agent.update(action, reward)
        total_reward += reward
        rewards.append(total_reward / (t + 1))  # average reward

    plt.plot(rewards, label=f"epsilon={eps}", color=colors[i])

plt.title("Average Reward for Different Epsilons (alpha = -1.0)")
plt.xlabel("Step")
plt.ylabel("Average Reward")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Test for sample average and constant step size
alphas = [-1.0, 0.25]
colors = ['red', 'blue']

plt.figure(figsize=(8, 5))
for i, alpha in enumerate(alphas):
    # Use a different seed per experiment
    env_rng = np.random.default_rng(seed=300 + i)
    agent_rng = np.random.default_rng(seed=400 + i)

    env = Environment(nr_of_bandits, rng_min, rng_max, rng=env_rng)
    agent = EpsilonGreedy(nr_of_bandits, epsilon=0.25, alpha=alpha, rng=agent_rng)

    rewards = []
    total_reward = 0
    for t in range(N):
        action = agent.control_action()
        reward = env.observe(action)
        agent.update(action, reward)
        total_reward += reward
        rewards.append(total_reward / (t + 1))  # average reward

    label = "alpha=-1.0 (sample avg)" if alpha == -1.0 else f"alpha={alpha}"
    plt.plot(rewards, label=label, color=colors[i])

plt.title("Average Reward for Different Alphas (epsilon = 0.25)")
plt.xlabel("Step")
plt.ylabel("Average Reward")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
