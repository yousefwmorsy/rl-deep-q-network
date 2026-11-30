import random
from collections import deque, namedtuple
import numpy as np
import torch

Transition = namedtuple("Transition", ("state", "action", "reward", "next_state", "done"))

class ReplayMemory:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity) # oldest items drop off automatically

    def push(self, state, action, reward, next_state, done):
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size, device):
        batch = random.sample(self.buffer, batch_size)
        batch = Transition(*zip(*batch)) # list of tuples -> tuple of lists

        states = torch.as_tensor(np.array(batch.state), dtype=torch.float32, device=device)
        actions = torch.as_tensor(batch.action, dtype=torch.int64,   device=device).unsqueeze(1)
        rewards = torch.as_tensor(batch.reward, dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.as_tensor(np.array(batch.next_state), dtype=torch.float32, device=device)
        dones = torch.as_tensor(batch.done, dtype=torch.float32, device=device).unsqueeze(1)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)