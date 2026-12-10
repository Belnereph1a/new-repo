import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from algorithms.dqn import DQN


class DQNAgent:

    def __init__(self, number_of_actions):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.policy_net = DQN(number_of_actions).to(self.device)

        self.target_net = DQN(number_of_actions).to(self.device)

        # Initially synchronize both networks
        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

        self.target_net.eval()

        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=0.00025
        )

        self.gamma = 0.99

    def learn(self, batch):

        states, actions, rewards, next_states, dones = zip(*batch)

        states = np.asarray(states, dtype=np.float32)
        next_states = np.asarray(next_states, dtype=np.float32)

        states = torch.as_tensor(
            states, dtype=torch.float32, device=self.device
        )

        actions = torch.tensor(
            actions, dtype=torch.long, device=self.device
        )

        rewards = torch.tensor(
            rewards, dtype=torch.float32, device=self.device
        )

        next_states = torch.as_tensor(
            next_states, dtype=torch.float32, device=self.device
        )

        dones = torch.tensor(
            dones, dtype=torch.float32, device=self.device
        )

        # Current Q-values
        current_q = self.policy_net(states).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        # Target Q-values
        with torch.no_grad():

            next_q = self.target_net(next_states).max(1)[0]

            target_q = rewards + self.gamma * next_q * (1 - dones)

        # Calculate loss
        loss = nn.functional.smooth_l1_loss(
            current_q, target_q
        )

        # Update policy network
        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()

        return loss.item()

    def update_target_network(self):

        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )
