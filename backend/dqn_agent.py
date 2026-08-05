"""
Deep Q-Network agent with Double DQN, experience replay, and epsilon-greedy exploration.
Fixed action space of MAX_ACTIONS with action masking for variable-degree intersections.
"""

import os
import random
from collections import deque
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from graph_env import MAX_ACTIONS


class DQNNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.buf: deque = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        next_mask: np.ndarray,
    ) -> None:
        self.buf.append((state, action, reward, next_state, done, next_mask))

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch = random.sample(self.buf, batch_size)
        states, actions, rewards, next_states, dones, masks = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
            np.array(masks, dtype=bool),
        )

    def __len__(self) -> int:
        return len(self.buf)


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int = MAX_ACTIONS,
        lr: float = 1e-3,
        gamma: float = 0.95,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay: float = 0.9995,
        batch_size: int = 64,
        target_update_freq: int = 100,
        device: Optional[str] = None,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self._update_count = 0

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"DQNAgent device: {self.device}")

        self.policy_net = DQNNetwork(state_dim, action_dim).to(self.device)
        self.target_net = DQNNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay = ReplayBuffer()
        self.loss_fn = nn.HuberLoss()

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, state: np.ndarray, neighbors: List[int]) -> int:
        n_valid = min(len(neighbors), self.action_dim)
        if n_valid == 0:
            return 0

        if random.random() < self.epsilon:
            return random.randint(0, n_valid - 1)

        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q = self.policy_net(s).squeeze(0).cpu().numpy()
            # mask invalid
            q[n_valid:] = -1e9
            return int(np.argmax(q))

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def update(self) -> Optional[float]:
        if len(self.replay) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, next_masks = self.replay.sample(
            self.batch_size
        )

        s = torch.FloatTensor(states).to(self.device)
        a = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        r = torch.FloatTensor(rewards).to(self.device)
        ns = torch.FloatTensor(next_states).to(self.device)
        d = torch.FloatTensor(dones).to(self.device)

        current_q = self.policy_net(s).gather(1, a).squeeze(1)

        with torch.no_grad():
            next_q_online = self.policy_net(ns)
            nm = torch.BoolTensor(next_masks).to(self.device)
            next_q_online[~nm] = -1e9                          # mask invalid actions
            best_actions = next_q_online.argmax(1, keepdim=True)
            next_q = self.target_net(ns).gather(1, best_actions).squeeze(1)
            target_q = r + self.gamma * next_q * (1.0 - d)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        self._update_count += 1
        if self._update_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)
        return float(loss.item())

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str = "dqn_model.pth") -> None:
        torch.save(
            {
                "policy": self.policy_net.state_dict(),
                "target": self.target_net.state_dict(),
                "epsilon": self.epsilon,
                "updates": self._update_count,
            },
            path,
        )
        print(f"Model saved → {path}")

    def load(self, path: str = "dqn_model.pth") -> bool:
        if not os.path.exists(path):
            return False
        ckpt = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(ckpt["policy"])
        self.target_net.load_state_dict(ckpt["target"])
        self.epsilon = ckpt.get("epsilon", self.eps_end)
        self._update_count = ckpt.get("updates", 0)
        print(f"Model loaded ← {path}  (ε={self.epsilon:.3f})")
        return True

    # ------------------------------------------------------------------
    # Greedy inference
    # ------------------------------------------------------------------

    def greedy_path(
        self, env: Any, origin_node: int, dest_node: int, max_steps: int = 300
    ) -> List[int]:
        self.policy_net.eval()
        current = origin_node
        path = [current]
        visited = {current}

        for _ in range(max_steps):
            if current == dest_node:
                break

            neighbors = env.get_neighbors(current)
            if not neighbors:
                break

            state = env.encode_state(current, dest_node)
            with torch.no_grad():
                s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q = self.policy_net(s).squeeze(0).cpu().numpy()

            n_valid = min(len(neighbors), self.action_dim)
            # prefer unvisited neighbors
            best_idx, best_q = -1, -np.inf
            for i in range(n_valid):
                if neighbors[i] not in visited and q[i] > best_q:
                    best_q = q[i]
                    best_idx = i
            if best_idx == -1:
                best_idx = int(np.argmax(q[:n_valid]))

            current = neighbors[best_idx]
            path.append(current)
            visited.add(current)

        self.policy_net.train()
        return path
