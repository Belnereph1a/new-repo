
from catch_environment import CatchGameEnv

env = CatchGameEnv()

state, info = env.reset()

print("Initial State:", state)

for i in range(10):

    action = env.action_space.sample()

    next_state, reward, terminated, truncated, info = env.step(action)

    print("Action:", action)
    print("Next State:", next_state)
    print("Reward:", reward)
    print("Info:", info)

    if terminated or truncated:
        break

env.close()
