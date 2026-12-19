from catch_environment import CatchGameEnv

env = CatchGameEnv()

state, info = env.reset(seed=42)

print("Initial state:", state)
print("Initial score:", env.score)

for step in range(10):
    action = env.action_space.sample()

    state, reward, terminated, truncated, info = env.step(action)

    print(
        f"Step: {step + 1} | "
        f"Action: {action} | "
        f"Reward: {reward} | "
        f"State: {state}"
    )

    if terminated or truncated:
        break

env.close()

print("Environment test completed!")