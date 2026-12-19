
import torch
import csv
import os

from catch_environment import CatchGameEnv
from catch_dqn import DQNAgent

EPISODES = 100
MAX_STEPS = 1000

env = CatchGameEnv()
agent = DQNAgent()

model_path = "models/catch_dqn_final.pth"

if not os.path.exists(model_path):
    raise FileNotFoundError("Trained DQN model not found!")

agent.policy_net.load_state_dict(
    torch.load(model_path, map_location=agent.device)
)

agent.policy_net.eval()

# Disable random exploration during evaluation
agent.epsilon = 0.0

scores = []
rewards = []

os.makedirs("results", exist_ok=True)

with open(
    "results/catch_dqn_evaluation.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Episode",
        "Score",
        "Total Reward",
        "Steps"
    ])

    for episode in range(1, EPISODES + 1):

        state, info = env.reset()

        total_reward = 0
        steps = 0

        for step in range(MAX_STEPS):

            action = agent.select_action(state)

            next_state, reward, terminated, truncated, info = env.step(action)

            state = next_state
            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        scores.append(info["score"])
        rewards.append(total_reward)

        writer.writerow([
            episode,
            info["score"],
            round(total_reward, 2),
            steps
        ])

        print(
            f"Evaluation: {episode}/{EPISODES} | "
            f"Score: {info['score']} | "
            f"Reward: {total_reward:.2f}"
        )

print("\n========== DQN EVALUATION ==========")
print("Average Score:", sum(scores) / EPISODES)
print("Best Score:", max(scores))
print("Worst Score:", min(scores))
print("Average Reward:", sum(rewards) / EPISODES)

env.close()
