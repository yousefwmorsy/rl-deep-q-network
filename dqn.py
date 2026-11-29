"""DQN (one network) and Double-DQN agents for CartPole-v1.

Follows the CMPS458 Q-Learning lecture:
- DQN: a single Q-network estimates Q(s, .) and bootstraps the next-state max.
- DDQN: the policy net picks a*, the target net evaluates Q(s', a*; theta2).
        The target is kept stable with a Polyak (soft) update and gradients are
        clipped ("Clipped DDQN").
"""

import math
import random
from collections import deque, namedtuple

import torch
import torch.nn as nn
import torch.nn.functional as F

Transition = namedtuple("Transition", ("state", "action", "next_state", "reward"))


class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class QNetwork(nn.Module):
    def __init__(self, n_obs, n_actions, hidden=(128, 128)):
        super().__init__()
        layers = []
        prev = n_obs
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.ReLU()]
            prev = width
        layers.append(nn.Linear(prev, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(self, n_observations, n_actions, device, algorithm="dqn", gamma=0.99,
                 eps_start=0.9, eps_end=0.01, eps_decay=2500, lr=3e-4,
                 memory_size=10000, batch_size=128, tau=0.005, hidden=(128, 128)):
        if algorithm not in ("dqn", "ddqn"):
            raise ValueError("algorithm must be 'dqn' or 'ddqn'")
        self.n_actions = n_actions
        self.device = torch.device(device)
        self.algorithm = algorithm
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.batch_size = batch_size
        self.tau = tau
        self.steps_done = 0
        self.last_epsilon = eps_start

        self.policy_net = QNetwork(n_observations, n_actions, hidden).to(self.device)
        # Vanilla DQN has no target network; only DDQN decouples action selection
        # from evaluation with a second (slowly updated) network.
        if self.algorithm == "ddqn":
            self.target_net = QNetwork(n_observations, n_actions, hidden).to(self.device)
            self.target_net.load_state_dict(self.policy_net.state_dict())
        else:
            self.target_net = None

        self.optimizer = torch.optim.AdamW(self.policy_net.parameters(), lr=lr, amsgrad=True)
        self.memory = ReplayMemory(memory_size)

    @property
    def epsilon(self):
        return self.eps_end + (self.eps_start - self.eps_end) * math.exp(-self.steps_done / self.eps_decay)

    def select_action(self, state, greedy=False):
        eps = self.epsilon
        if not greedy:
            self.last_epsilon = eps
            self.steps_done += 1
        if greedy or random.random() > eps:
            with torch.no_grad():
                return self.policy_net(state).argmax(1, keepdim=True)
        return torch.tensor([[random.randrange(self.n_actions)]], device=self.device, dtype=torch.long)

    def push_transition(self, *args):
        self.memory.push(*args)

    def optimize_model(self):
        if len(self.memory) < self.batch_size:
            return None

        batch = Transition(*zip(*self.memory.sample(self.batch_size)))
        non_final_mask = torch.tensor([s is not None for s in batch.next_state], device=self.device, dtype=torch.bool)

        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)

        # Q(s, a; theta) from the network being trained.
        q_values = self.policy_net(state_batch).gather(1, action_batch).squeeze(1)
        next_q = torch.zeros(self.batch_size, device=self.device)

        if non_final_mask.any():
            next_states = torch.cat([s for s in batch.next_state if s is not None])
            with torch.no_grad():
                if self.algorithm == "ddqn":
                    # a* = argmax_a' Q(s', a'; theta1), value = Q(s', a*; theta2)
                    best_actions = self.policy_net(next_states).argmax(1, keepdim=True)
                    next_q[non_final_mask] = self.target_net(next_states).gather(1, best_actions).squeeze(1)
                else:
                    # DQN bootstraps from the same network: max_a' Q(s', a'; theta)
                    next_q[non_final_mask] = self.policy_net(next_states).max(1).values

        target = reward_batch + self.gamma * next_q  # terminal next states stay 0
        loss = F.smooth_l1_loss(q_values, target)  # Huber / TD loss

        self.optimizer.zero_grad()
        loss.backward()
        if self.algorithm == "ddqn":
            torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()

        td_error = (target - q_values).abs().mean().item()
        return {"loss": loss.item(), "q_mean": q_values.mean().item(),
                "target_q_mean": target.mean().item(), "td_error": td_error}

    def soft_update_target(self):
        """Polyak update theta2 <- tau * theta1 + (1 - tau) * theta2 (DDQN only)."""
        if self.target_net is None:
            return
        with torch.no_grad():
            for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
                target_param.lerp_(policy_param, self.tau)

    def hard_update_target(self):
        """Occasionally overwrite the target net with the policy net (DDQN only)."""
        if self.target_net is not None:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path, config=None):
        torch.save({"algorithm": self.algorithm, "policy_state_dict": self.policy_net.state_dict(),
                    "config": config or {}}, path)

    @classmethod
    def load(cls, path, device=None, n_observations=4, n_actions=2):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        config = checkpoint.get("config", {})
        agent = cls(
            n_observations=n_observations, n_actions=n_actions, device=device,
            algorithm=config.get("algorithm", checkpoint.get("algorithm", "dqn")),
            gamma=config.get("gamma", 0.99), eps_start=config.get("eps_start", 0.9),
            eps_end=config.get("eps_end", 0.01), eps_decay=config.get("eps_decay", 2500),
            lr=config.get("lr", 3e-4), memory_size=config.get("memory_size", 10000),
            batch_size=config.get("batch_size", 128), tau=config.get("tau", 0.005),
        )
        agent.policy_net.load_state_dict(checkpoint["policy_state_dict"])
        if agent.target_net is not None:
            agent.target_net.load_state_dict(agent.policy_net.state_dict())
        return agent
