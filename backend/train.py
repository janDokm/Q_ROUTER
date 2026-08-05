#!/usr/bin/env python3
"""
Training script for the DQN route optimizer.

Usage:
    python train.py --place "Berkeley, California, USA" --episodes 5000
"""

import argparse
import os

import networkx as nx
import numpy as np

from dqn_agent import DQNAgent
from graph_env import MAX_ACTIONS, GraphEnvironment


def train(
    place_name: str = "Kuala Lumpur, Malaysia",
    episodes: int = 5000,
    max_steps: int = 150,
    save_every: int = 500,
    model_path: str = "dqn_model.pth",
) -> None:
    print(f"\n{'='*60}")
    print(f"  DQN Route Optimizer — Training")
    print(f"  Place : {place_name}")
    print(f"  Episodes: {episodes}")
    print(f"{'='*60}\n")

    env = GraphEnvironment(place_name)
    agent = DQNAgent(state_dim=env.STATE_DIM, action_dim=MAX_ACTIONS)
    agent.load(model_path)  # resume if checkpoint exists

    rewards_log: list[float] = []
    lengths_log: list[int] = []
    successes = 0

    for ep in range(episodes):
        # sample a valid OD pair; bias toward nearby nodes early in training
        for _ in range(30):
            start, end, state = env.reset()
            try:
                path = nx.shortest_path(env.G, start, end, weight="travel_time")
                # during first 20 % of episodes, keep paths short (≤ 40 hops)
                if ep < episodes * 0.2 and len(path) > 40:
                    continue
                break
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue

        current = start
        visited = {current}
        ep_reward = 0.0
        ep_steps = 0

        for step in range(max_steps):
            neighbors = env.get_neighbors(current)
            if not neighbors:
                break

            action = agent.select_action(state, neighbors)
            next_node, reward, done, next_state = env.step(
                current, end, action, neighbors, visited
            )

            # build next-state action mask for Double DQN target
            next_mask = np.zeros(MAX_ACTIONS, dtype=bool)
            if not done:
                nn_list = env.get_neighbors(next_node)
                next_mask[: min(len(nn_list), MAX_ACTIONS)] = True

            agent.replay.push(state, action, reward, next_state, done, next_mask)
            agent.update()

            current = next_node
            state = next_state
            visited.add(current)
            ep_reward += reward
            ep_steps = step + 1

            if done:
                if current == end:
                    successes += 1
                break

        rewards_log.append(ep_reward)
        lengths_log.append(ep_steps)

        if (ep + 1) % 100 == 0:
            avg_r = np.mean(rewards_log[-100:])
            avg_l = np.mean(lengths_log[-100:])
            sr = successes / (ep + 1) * 100
            print(
                f"Ep {ep+1:5d}/{episodes} | "
                f"AvgReward {avg_r:8.1f} | "
                f"AvgSteps {avg_l:5.1f} | "
                f"Success {sr:5.1f}% | "
                f"ε {agent.epsilon:.3f}"
            )

        if (ep + 1) % save_every == 0:
            agent.save(model_path)

    agent.save(model_path)
    print(f"\nTraining complete — {successes}/{episodes} episodes reached destination.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--place", default="Kuala Lumpur, Malaysia")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--model", default="dqn_model.pth")
    args = parser.parse_args()

    train(
        place_name=args.place,
        episodes=args.episodes,
        max_steps=args.max_steps,
        save_every=args.save_every,
        model_path=args.model,
    )
