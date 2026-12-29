"""Small pure-JAX networks. Parameters are plain lists of dicts."""
from typing import Sequence

import jax
import jax.numpy as jnp

_orthogonal = jax.nn.initializers.orthogonal
LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


def init_mlp(key, sizes: Sequence[int], layer_norm: bool = False, out_scale: float = 1.0):
    params = []
    for i, k in enumerate(jax.random.split(key, len(sizes) - 1)):
        last = i == len(sizes) - 2
        scale = out_scale if last else jnp.sqrt(2.0)
        layer = {"w": _orthogonal(scale)(k, (sizes[i], sizes[i + 1]), jnp.float32),
                 "b": jnp.zeros((sizes[i + 1],), jnp.float32)}
        if layer_norm and not last:
            layer["ln_scale"] = jnp.ones((sizes[i + 1],), jnp.float32)
            layer["ln_bias"] = jnp.zeros((sizes[i + 1],), jnp.float32)
        params.append(layer)
    return params


def _activate(layer, x):
    if "ln_scale" in layer:
        x = x - x.mean(-1, keepdims=True)
        x = x * jax.lax.rsqrt((x ** 2).mean(-1, keepdims=True) + 1e-6) * layer["ln_scale"] + layer["ln_bias"]
    return jax.nn.relu(x)


def _finish_mlp(params, h):
    """Rest of the network, given the first layer's pre-activation."""
    h = _activate(params[0], h)
    for layer in params[1:-1]:
        h = _activate(layer, h @ layer["w"] + layer["b"])
    return h @ params[-1]["w"] + params[-1]["b"]


def apply_mlp(params, x):
    return _finish_mlp(params, x @ params[0]["w"] + params[0]["b"])


# ---------------------------------------------------------------- actor


def init_actor(key, obs_dim: int, act_dim: int, hidden: Sequence[int], log_std_offset: float = 0.0):
    """log_std = scale * output + offset, both trained (Cal-QL starts them at 1 and -1)."""
    return {"mlp": init_mlp(key, [obs_dim, *hidden, 2 * act_dim], out_scale=1e-2),
            "log_std_scale": jnp.float32(1.0), "log_std_offset": jnp.float32(log_std_offset)}


def actor_dist(params, obs):
    mean, log_std = jnp.split(apply_mlp(params["mlp"], obs), 2, axis=-1)
    log_std = params["log_std_scale"] * log_std + params["log_std_offset"]
    return mean, jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)


def sample_tanh_gaussian(key, mean, log_std, n: int = None):
    """Samples tanh(N(mean, std)) with log-probabilities.

    n=None: one action per state, shapes (B, A) and (B,).
    n=k:    k actions per state, shapes (B, k, A) and (B, k).
    """
    if n is not None:
        mean, log_std = mean[:, None], log_std[:, None]
    shape = mean.shape if n is None else (mean.shape[0], n, mean.shape[2])
    eps = jax.random.normal(key, shape)
    u = mean + jnp.exp(log_std) * eps
    logp = (-0.5 * eps ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi)).sum(-1)
    log_det = (2.0 * (jnp.log(2.0) - u - jax.nn.softplus(-2.0 * u))).sum(-1)
    return jnp.tanh(u), logp - log_det


# --------------------------------------------------------------- critics


def init_critics(key, obs_dim: int, act_dim: int, hidden: Sequence[int], num_qs: int,
                 layer_norm: bool, out_scale: float = 1.0):
    return [init_mlp(k, [obs_dim + act_dim, *hidden, 1], layer_norm, out_scale)
            for k in jax.random.split(key, num_qs)]


def _apply_critic(params, obs, act):
    """act (B, A) gives (B,). act (B, k, A), k actions for each state, gives (B, k)."""
    first = params[0]
    w_obs, w_act = first["w"][:obs.shape[1]], first["w"][obs.shape[1]:]
    h_obs = obs @ w_obs + first["b"]           # computed once per state, shared by its actions
    if act.ndim == 2:
        return _finish_mlp(params, h_obs + act @ w_act)[:, 0]
    B, k, A = act.shape
    h = (h_obs[:, None] + (act.reshape(B * k, A) @ w_act).reshape(B, k, -1)).reshape(B * k, -1)
    return _finish_mlp(params, h).reshape(B, k)


def apply_critics(params, obs, act):
    """Q-values of every critic, stacked on a new first axis."""
    return jnp.stack([_apply_critic(p, obs, act) for p in params])
