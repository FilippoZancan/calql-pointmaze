"""Numpy replay buffers and mixed offline/online batches."""
from typing import Dict, Optional

import numpy as np

KEYS = ("observations", "actions", "rewards", "next_observations", "masks", "mc_returns")


class ReplayBuffer:
    """Filled one finished episode at a time, because the return floor of a step
    is only known once its episode is over."""

    def __init__(self, obs_dim: int, act_dim: int, capacity: int):
        self.capacity, self.size = capacity, 0
        shapes = {"observations": (obs_dim,), "next_observations": (obs_dim,), "actions": (act_dim,)}
        self.data = {k: np.zeros((capacity, *shapes.get(k, ())), np.float32) for k in KEYS}

    @classmethod
    def from_transitions(cls, data: Dict[str, np.ndarray]) -> "ReplayBuffer":
        buf = cls.__new__(cls)
        buf.capacity = buf.size = len(data["rewards"])
        buf.data = {k: data[k] for k in KEYS}
        return buf

    def add_episode(self, ep: Dict[str, np.ndarray]):
        n = len(ep["rewards"])
        if self.size + n > self.capacity:
            raise ValueError("replay buffer is full")
        for k in KEYS:
            self.data[k][self.size:self.size + n] = ep[k]
        self.size += n

    def sample(self, n: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        idx = rng.integers(0, self.size, size=n)
        return {k: v[idx] for k, v in self.data.items()}


def sample_batch(online: Optional[ReplayBuffer], offline: Optional[ReplayBuffer], batch_size: int,
                 offline_ratio: float, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """`offline_ratio` of the batch from the dataset, the rest from online data.
    If only one source is given (or has data), it fills the whole batch."""
    if offline is None:
        return online.sample(batch_size, rng)
    if online is None or online.size == 0:
        return offline.sample(batch_size, rng)
    n_off = int(round(batch_size * offline_ratio))
    off, on = offline.sample(n_off, rng), online.sample(batch_size - n_off, rng)
    return {k: np.concatenate([off[k], on[k]]) for k in KEYS}
