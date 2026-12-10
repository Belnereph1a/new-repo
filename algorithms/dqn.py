
import torch
import torch.nn as nn


class DQN(nn.Module):

    def __init__(self, number_of_actions):
        super().__init__()

        self.network = nn.Sequential(

            # Convolutional layers
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),

            nn.Flatten(),

            # Fully connected layers
            nn.Linear(3136, 512),
            nn.ReLU(),

            nn.Linear(512, number_of_actions)
        )

    def forward(self, state):
        return self.network(state)


if __name__ == "__main__":

    import gymnasium as gym
    import ale_py

    gym.register_envs(ale_py)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    env = gym.make("ALE/Breakout-v5")

    number_of_actions = env.action_space.n

    model = DQN(number_of_actions).to(device)

    sample_state = torch.randn(
        1, 4, 84, 84, device=device
    )

    output = model(sample_state)

    print("Device:", device)
    print("GPU:", torch.cuda.get_device_name(0)
          if torch.cuda.is_available() else "CPU")
    print("Number of actions:", number_of_actions)
    print("Output shape:", output.shape)

    env.close()
