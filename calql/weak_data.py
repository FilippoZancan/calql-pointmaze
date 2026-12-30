"""Offline data from a weaker agent than Minari's.

Minari's planner always takes the shortest path, so nearly every episode
succeeds. This one gets lost: each time it reaches the middle of a cell it
walks to a random neighbouring cell with probability `wander`, and otherwise
takes the next cell of the shortest path. At 0 it is about as good as Minari's
planner, at 1 it ignores the goal. Episodes have random starts and goals and
stop at the goal or at the maze's time limit.

The steering is the one Minari's data was made with: a PD controller plus
Gaussian noise on every action. The result has the form of `data.load_offline`.
"""
import os
from collections import deque

import numpy as np

from calql import data as D

NOISE_STD = 0.5
ARRIVED = 0.1       # distance at which a waypoint counts as reached


def neighbours(maze_map):
    """Free cells next to each free cell."""
    free = {(i, j) for i, row in enumerate(maze_map) for j, c in enumerate(row) if c != 1}
    return {(i, j): [c for c in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)) if c in free] for i, j in free}


def next_cells(graph, goal):
    """For every cell, the next one on a shortest path to `goal`."""
    step, queue = {goal: goal}, deque([goal])
    while queue:
        cell = queue.popleft()
        for n in graph[cell]:
            if n not in step:
                step[n] = cell
                queue.append(n)
    return step


def collect(maze: str, wander: float, steps: int, discount: float, seed: int = 0):
    """Whole episodes until at least `steps` transitions."""
    env = D.make_env(maze, goal="random")
    layout = env.unwrapped.maze
    graph = neighbours(layout.maze_map)
    centre = {c: layout.cell_rowcol_to_xy(np.array(c)) for c in graph}
    routes = {c: next_cells(graph, c) for c in graph}
    rng = np.random.default_rng(seed)
    episodes, total = [], 0
    obs, _ = env.reset(seed=seed)
    while total < steps:
        goal = obs["desired_goal"]
        goal_cell = tuple(int(i) for i in layout.cell_xy_to_rowcol(goal))
        cell = tuple(int(i) for i in layout.cell_xy_to_rowcol(obs["achieved_goal"]))
        route = routes[goal_cell]
        observation, goals, actions, rewards = [obs["observation"]], [goal], [], []
        target = route[cell]
        done = False
        while not done:
            xy = goal if target == goal_cell else centre[target]
            pos, vel = obs["observation"][:2], obs["observation"][2:]
            if np.hypot(*(xy - pos)) <= ARRIVED:
                options = graph[target]
                target = options[rng.integers(len(options))] if rng.random() < wander else route[target]
                xy = goal if target == goal_cell else centre[target]
            a = np.clip(10.0 * (xy - pos) - vel + NOISE_STD * rng.standard_normal(2), -1, 1).astype(np.float32)
            obs, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            observation.append(obs["observation"])
            goals.append(goal)
            actions.append(a)
            rewards.append(r)
        episodes.append(D.episode_to_transitions(np.stack(observation), np.stack(goals), np.stack(actions),
                                                 rewards, discount))
        total += len(rewards)
        obs, _ = env.reset()
    return D.join_episodes(episodes)


def load(maze: str, wander: float, discount: float, steps: int = 1_000_000):
    """The same dataset for every method and seed, made once and kept in data/."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    path = os.path.join(root, f"{maze}_wander{wander:g}_{steps}_g{discount:g}.npz")
    if not os.path.exists(path):
        print(f"Making {path} (a few minutes) ...", flush=True)
        os.makedirs(root, exist_ok=True)
        data, info = collect(maze, wander, steps, discount)
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(tmp, info=np.array([info], dtype=object), **data)
        os.replace(tmp, path)
    with np.load(path, allow_pickle=True) as f:
        return {k: f[k] for k in f.files if k != "info"}, f["info"][0]
