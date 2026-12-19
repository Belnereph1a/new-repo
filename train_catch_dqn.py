
import torch
import csv
import os

from catch_environment import CatchGameEnv
from catch_dqn import DQNAgent


# Training settings
EPISODES = 500
MAX_STEPS = 1000

env = CatchGameEnv()
agent = DQNAgent()

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# CSV file for recording training results
csv_file = open(
    "results/catch_dqn_results.csv",
    "w",
    newline=""
)

writer = csv.writer(csv_file)

writer.writerow([
    "Episode",
    "Score",
    "Total Reward",
    "Average Loss",
    "Epsilon",
    "Steps"
])

print("Starting DQN Training...")
print("Device:", agent.device)

for episode in range(1, EPISODES + 1):

    state, info = env.reset()

    total_reward = 0
    losses = []
    steps = 0

    for step in range(MAX_STEPS):

        action = agent.select_action(state)

        next_state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        agent.remember(
            state,
            action,
            reward,
            next_state,
            done
        )

        loss = agent.train()

        if loss is not None:
            losses.append(loss)

        state = next_state
        total_reward += reward
        steps += 1

        if done:
            break

    average_loss = (
        sum(losses) / len(losses)
        if losses else 0
    )

    writer.writerow([
        episode,
        info["score"],
        round(total_reward, 2),
        round(average_loss, 6),
        round(agent.epsilon, 4),
        steps
    ])

    csv_file.flush()

    print(
        f"Episode: {episode}/{EPISODES} | "
        f"Score: {info['score']} | "
        f"Reward: {total_reward:.2f} | "
        f"Loss: {average_loss:.4f} | "
        f"Epsilon: {agent.epsilon:.3f}"
    )

    # Save checkpoint
    if episode % 50 == 0:

        torch.save(
            agent.policy_net.state_dict(),
            f"models/catch_dqn_episode_{episode}.pth"
        )

# Save final model
torch.save(
    agent.policy_net.state_dict(),
    "models/catch_dqn_final.pth"
)

csv_file.close()
env.close()

print("\nDQN Training Completed!")
print("Model saved successfully.")
print("Results saved in results/catch_dqn_results.csv")
