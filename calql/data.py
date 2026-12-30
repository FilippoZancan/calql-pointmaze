"""PointMaze environments, Minari datasets, and the Monte-Carlo return floor.

Three things here are easy to get wrong, so they live in one place:

1. Goal endings. Minari marks "goal reached" as a truncation, because its
   collection env never ends. Here reaching the goal is a true ending
   everywhere: mask 0 in the data, terminated=True in the env, and the end of
   the sum in the return floor.
2. Stale goals. The collection env draws a new goal *after* returning the
   observation in which the old goal was reached, and that observation is also
   the first one of the next episode. So the first `desired_goal` of nearly
   every Minari episode is the previous goal. We use the last one throughout.
3. Rewards. Training sees reward * 10 - 5 (as in Cal-QL's AntMaze runs): -5
   per step and +5 on reaching the goal.
"""
from typing import Dict, List

import numpy as np

REWARD_SCALE = 10.0
REWARD_BIAS = -5.0
ACTION_CLIP = 0.99999

OBS_DIM = 6  # x, y, vx, vy, goal_x, goal_y
ACT_DIM = 2

G = "g"
# The maps of Minari's evaluation envs: one fixed goal cell, random start cells.
# The datasets use the same walls with random goals.
MAZES = {
    "umaze": dict(
        dataset="D4RL/pointmaze/umaze-v2", env_id="PointMaze_UMaze-v3", max_episode_steps=300,
        eval_map=[[1, 1, 1, 1, 1],
                  [1, G, 0, 0, 1],
                  [1, 1, 1, 0, 1],
                  [1, 0, 0, 0, 1],
                  [1, 1, 1, 1, 1]]),
    "medium": dict(
        dataset="D4RL/pointmaze/medium-v2", env_id="PointMaze_Medium-v3", max_episode_steps=600,
        eval_map=[[1, 1, 1, 1, 1, 1, 1, 1],
                  [1, 0, 0, 1, 1, 0, 0, 1],
                  [1, 0, 0, 1, 0, 0, 0, 1],
                  [1, 1, 0, 0, 0, 1, 1, 1],
                  [1, 0, 0, 1, 0, 0, 0, 1],
                  [1, 0, 1, 0, 0, 1, 0, 1],
                  [1, 0, 0, 0, 1, 0, G, 1],
                  [1, 1, 1, 1, 1, 1, 1, 1]]),
    "large": dict(
        dataset="D4RL/pointmaze/large-v2", env_id="PointMaze_Large-v3", max_episode_steps=800,
        eval_map=[[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                  [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1],
                  [1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
                  [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
                  [1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1],
                  [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1],
                  [1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1],
                  [1, 0, 0, 1, 0, 0, 0, 1, 0, G, 0, 1],
                  [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]),
}


# ---------------------------------------------------------------- env


def make_env(maze: str, goal: str = "fixed"):
    """Sparse PointMaze that ends when the goal is reached.

    goal="fixed": Minari's evaluation map (one goal, random starts).
    goal="random": a new random goal every episode, like the dataset.
    """
    import gymnasium as gym
    import gymnasium_robotics

    gym.register_envs(gymnasium_robotics)
    spec = MAZES[maze]
    kwargs = {"maze_map": spec["eval_map"]} if goal == "fixed" else {}
    return gym.make(spec["env_id"], continuing_task=False, reset_target=False,
                    max_episode_steps=spec["max_episode_steps"], **kwargs)


def flatten_obs(obs) -> np.ndarray:
    """Position and velocity plus the goal. (`achieved_goal` repeats the position.)"""
    return np.concatenate([obs["observation"], obs["desired_goal"]], axis=-1).astype(np.float32)


# ------------------------------------------------------------- returns


def scale_reward(r):
    return np.asarray(r, np.float32) * REWARD_SCALE + REWARD_BIAS


def failure_return(discount: float) -> float:
    """Return of never reaching the goal: -5 per step forever, -500 at discount 0.99."""
    return REWARD_BIAS / (1.0 - discount)


def mc_returns(rewards: np.ndarray, reached_goal: bool, discount: float) -> np.ndarray:
    """Cal-QL's floor: discounted return-to-go of each step of one episode.

    `rewards` are already scaled. An episode that stops without reaching the
    goal (time limit) is treated as failing forever, as in the authors' code.
    """
    if not reached_goal:
        return np.full(len(rewards), failure_return(discount), np.float32)
    out = np.zeros(len(rewards), np.float64)
    acc = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        acc = rewards[i] + discount * acc
        out[i] = acc
    return out.astype(np.float32)


# ------------------------------------------------------------- dataset


def episode_to_transitions(observation, desired_goal, actions, rewards, discount) -> Dict[str, np.ndarray]:
    """One Minari episode (T+1 observations, T actions) to T transitions."""
    raw = np.asarray(rewards, np.float32)
    hits = np.flatnonzero(raw > 0)
    n = int(hits[0]) + 1 if len(hits) else len(raw)   # stop at the first goal hit
    reached = len(hits) > 0
    # The whole episode chases the goal shown at its end; see "stale goals" above.
    goal = np.broadcast_to(np.asarray(desired_goal)[n], (n + 1, 2))
    obs = np.concatenate([np.asarray(observation)[:n + 1], goal], axis=1).astype(np.float32)
    r = scale_reward(raw[:n])
    masks = np.ones(n, np.float32)
    if reached:
        masks[-1] = 0.0
    return {
        "observations": obs[:-1], "next_observations": obs[1:],
        "actions": np.clip(np.asarray(actions)[:n], -ACTION_CLIP, ACTION_CLIP).astype(np.float32),
        "rewards": r, "masks": masks, "mc_returns": mc_returns(r, reached, discount),
    }


def load_minari(maze: str):
    import minari
    return minari.load_dataset(MAZES[maze]["dataset"], download=True)


def join_episodes(eps: List[Dict[str, np.ndarray]]):
    """Returns (transitions, info) for a list of episodes."""
    data = {k: np.concatenate([e[k] for e in eps]) for k in eps[0]}
    info = {
        "n_transitions": len(data["rewards"]), "n_episodes": len(eps),
        "episodes_reaching_goal": int(sum(e["masks"][-1] == 0 for e in eps)),
        "mean_episode_length": float(np.mean([len(e["rewards"]) for e in eps])),
        "mean_mc_return": float(data["mc_returns"].mean()),
    }
    return data, info


def load_offline(maze: str, discount: float):
    """The whole Minari dataset, as (transitions, info)."""
    return join_episodes([
        episode_to_transitions(ep.observations["observation"], ep.observations["desired_goal"],
                               ep.actions, ep.rewards, discount)
        for ep in load_minari(maze).iterate_episodes()])
