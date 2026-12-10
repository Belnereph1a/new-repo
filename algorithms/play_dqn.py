
import torch
import numpy as np

from algorithms.agent import DQNAgent
from algorithms.environment import create_environment


def play():

    env = create_environment(render_mode="human")

    number_of_actions = env.action_space.n
    agent = DQNAgent(number_of_actions)

    checkpoint = "models/dqn_final.pth"

    agent.policy_net.load_state_dict(
        torch.load(checkpoint, map_location=agent.device)
    )

    agent.policy_net.eval()

    print("DQN AI is ready!")
    print("Device:", agent.device)

    state, info = env.reset()

    # Launch the ball
    state, reward, terminated, truncated, info = env.step(1)
    print("After FIRE:")
    print("Reward:", reward)
    print("Terminated:", terminated)
    print("Truncated:", truncated)
    print("Lives:", env.unwrapped.ale.lives())

    total_reward = reward
    previous_lives = env.unwrapped.ale.lives()

    step_count = 0
    while not (terminated or truncated):

        # Check whether the AI has lost a life
        current_lives = env.unwrapped.ale.lives()

        if current_lives < previous_lives:

            # Press FIRE to launch the ball again
            action = 1

        else:

            # Prepare observation for the neural network
            state_tensor = torch.as_tensor(
                np.asarray(state, dtype=np.float32) / 255.0,
                device=agent.device
            ).unsqueeze(0)

            # Let AI choose an action
            with torch.no_grad():
                action = agent.policy_net(
                    state_tensor
                ).argmax(dim=1).item()

        state, reward, terminated, truncated, info = env.step(action)

        print(
            "Action:", action,
            "| Reward:", reward,
            "| Terminated:", terminated,
            "| Truncated:", truncated,
            "| Lives:", env.unwrapped.ale.lives()
        )
        step_count += 1

        if step_count >= 500:
            print("Debug limit reached.")
            break

        total_reward += reward
        previous_lives = current_lives

    print("Game finished!")
    print("Total reward:", total_reward)

    env.close()


if __name__ == "__main__":
    play()
