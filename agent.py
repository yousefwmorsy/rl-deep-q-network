import random
import torch
import torch.nn as nn
import torch.optim as optim
from model import QNetwork
from memory import ReplayMemory

class Agent:
    def __init__(self, state_dim, action_dim, cfg, double=False, device="cpu"):
        self.action_dim = action_dim
        self.cfg = cfg
        self.double = double   
        self.device = device

        # two networks with identical architecture
        self.online = QNetwork(state_dim, action_dim).to(device)
        self.target = QNetwork(state_dim, action_dim).to(device)
        self.target.load_state_dict(self.online.state_dict()) # start identical
        self.target.eval() # never trained directly

        self.optimizer = optim.Adam(self.online.parameters(), lr=cfg["lr"])
        self.loss_fn = nn.SmoothL1Loss()     # Huber loss
        self.memory = ReplayMemory(cfg["memory_size"])

        self.epsilon = cfg["eps_start"]
        self.steps_done = 0                  # counts env steps, for target sync

    def act(self, state, greedy=False):
        # explore
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        # exploit
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return self.online(s).argmax(dim=1).item()

    def decay_epsilon(self):
        self.epsilon = max(self.cfg["eps_end"], self.epsilon * self.cfg["eps_decay"])

    def learn(self):
        if len(self.memory) < self.cfg["batch_size"]:
            return None                                   # not enough data yet

        states, actions, rewards, next_states, dones = \
            self.memory.sample(self.cfg["batch_size"], self.device)

        # 1) prediction: Q(s, a) for the action that was actually taken
        q_pred = self.online(states).gather(1, actions)   # [B, 1]

        # 2) target
        with torch.no_grad():
            if self.double:
                # DDQN: online net CHOOSES, target net EVALUATES
                best_actions = self.online(next_states).argmax(dim=1, keepdim=True) # [B, 1]
                next_q = self.target(next_states).gather(1, best_actions) # [B, 1]
            else:
                # DQN: target net both chooses and evaluates (max)
                next_q = self.target(next_states).max(dim=1, keepdim=True)[0] # [B, 1]

            q_target = rewards + self.cfg["gamma"] * next_q * (1 - dones)

        # 3) loss + gradient step
        loss = self.loss_fn(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()

        return loss.item()

    def step(self, state, action, reward, next_state, terminated):
        """Call once per env step: store, learn, maybe sync target."""
        self.memory.push(state, action, reward, next_state, terminated)
        loss = self.learn()

        self.steps_done += 1
        if self.steps_done % self.cfg["target_update"] == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss