import csv
import os
import random
import numpy as np
import torch

from algorithms.dqn import DQN
from algorithms.agent import DQNAgent
from algorithms.replay_memory import ReplayMemory
from algorithms.environment import create_environment


# Configuration
EPISODES = 100
MEMORY_CAPACITY = 50000
BATCH_SIZE = 32
WARMUP_STEPS = 1000
TARGET_UPDATE = 1000

EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 50000


def select_action(state, agent, epsilon, number_of_actions):

    if random.random() < epsilon:
        return random.randrange(number_of_actions)

    state_tensor = torch.as_tensor(
        state,
        dtype=torch.float32,
        device=agent.device
    ).unsqueeze(0) / 255.0

    with torch.no_grad():
        q_values = agent.policy_net(state_tensor)

    return q_values.argmax(dim=1).item()


def main():

    os.makedirs("models", exist_ok=True)

    env = create_environment()

    number_of_actions = env.action_space.n

    agent = DQNAgent(number_of_actions)

    memory = ReplayMemory(MEMORY_CAPACITY)

    total_steps = 0
    
    # Store training results for later comparison
    with open("training_history.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Episode",
            "Reward",
            "Steps",
            "Epsilon",
            "Average_Loss"
        ])

    print("Starting DQN training...")
    print("Training device:", agent.device)

    for episode in range(1, EPISODES + 1):

        state, info = env.reset()

        episode_reward = 0
        terminated = False
        truncated = False
        episode_losses = []
        while not (terminated or truncated):

            epsilon = EPSILON_END + (
                EPSILON_START - EPSILON_END
            ) * np.exp(-total_steps / EPSILON_DECAY)

            action = select_action(
                state, agent, epsilon, number_of_actions
            )

            next_state, reward, terminated, truncated, info = env.step(action)

            # Normalize observations before storing
            memory.push(
                np.asarray(state, dtype=np.float32) / 255.0,
                action,
                reward,
                np.asarray(next_state, dtype=np.float32) / 255.0,
                terminated or truncated
            )

            state = next_state
            episode_reward += reward
            total_steps += 1

            # Train the network
            if len(memory) >= max(BATCH_SIZE, WARMUP_STEPS):

                batch = memory.sample(BATCH_SIZE)

                loss = agent.learn(batch)
                episode_losses.append(loss)
            # Update target network periodically
            if total_steps % TARGET_UPDATE == 0:
                agent.update_target_network()

        print(
            f"Episode: {episode} | "
            f"Reward: {episode_reward} | "
            f"Steps: {total_steps} | "
            f"Epsilon: {epsilon:.3f}"
        )
        average_loss = (
        np.mean(episode_losses)
        if episode_losses else 0
        )

        with open("training_history.csv", "a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                episode,
                episode_reward,
                total_steps,
                epsilon,
                average_loss
            ])

        # Save model checkpoint
        if episode % 10 == 0:

            torch.save(
                agent.policy_net.state_dict(),
                f"models/dqn_episode_{episode}.pth"
            )

    torch.save(
        agent.policy_net.state_dict(),
        "models/dqn_final.pth"
    )

    env.close()

    print("DQN training completed!")


if __name__ == "__main__":
    main()
