"""The two learners.

* CalQLAgent: Cal-QL (Nakamoto et al., 2023), and CQL when calibrate=False.
  The only difference is one line: the jnp.maximum with the return floor.
  Follows https://github.com/nakamotoo/Cal-QL (JaxCQL/conservative_sac.py).
* RLPDAgent: RLPD (Ball et al., 2023). Given no offline data, it is the
  "online only" baseline (SAC with LayerNorm critics).
"""
from dataclasses import dataclass
from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from calql import networks as nets


@dataclass
class CalQLConfig:
    calibrate: bool = True             # True: Cal-QL, False: CQL
    actor_hidden: Tuple[int, ...] = (256, 256)
    critic_hidden: Tuple[int, ...] = (256, 256, 256, 256)
    actor_lr: float = 1e-4             # also the temperature's
    critic_lr: float = 3e-4            # also the penalty weight's
    discount: float = 0.99
    tau: float = 0.005
    n_actions: int = 4                 # sampled actions per state and source; paper: 10
    min_q_weight: float = 5.0
    target_action_gap: float = 0.8


@dataclass
class RLPDConfig:
    actor_hidden: Tuple[int, ...] = (256, 256)
    critic_hidden: Tuple[int, ...] = (256, 256, 256, 256)
    num_qs: int = 2                    # paper: 10
    num_min_qs: int = 1                # paper's AntMaze setting
    lr: float = 3e-4
    discount: float = 0.99
    tau: float = 0.005


class _Agent:
    """Shared acting code. Subclasses set self.state and self._update."""

    def update(self, batch):
        self.state, info = self._update(self.state, batch)
        return info

    def sample_action(self, obs):
        a, self.state["rng"] = _sample_action(self.state["actor"], obs[None], self.state["rng"])
        return np.asarray(a[0])

    def eval_actions(self, obs):
        return np.asarray(_eval_actions(self.state["actor"], obs))


@jax.jit
def _sample_action(actor, obs, rng):
    rng, key = jax.random.split(rng)
    return nets.sample_tanh_gaussian(key, *nets.actor_dist(actor, obs))[0], rng


@jax.jit
def _eval_actions(actor, obs):
    return jnp.tanh(nets.actor_dist(actor, obs)[0])


def _step(opt, grads, opt_state, params):
    updates, opt_state = opt.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state


# --------------------------------------------------------- Cal-QL / CQL


def conservative_gap(q_data, q_rand, q_next, q_cur, logp_next, logp_cur, floor, act_dim, calibrate):
    """logsumexp of Q over sampled actions, minus Q of the data action.

    q_data (critics, B); q_* (critics, B, n); logp_* (B, n); floor (B,).
    Cal-QL raises the policy's Q-values to the floor first, so the penalty
    stops pushing them down once they are below the return the data achieved.
    Random actions are never floored.
    """
    if calibrate:
        q_next = jnp.maximum(q_next, floor[:, None])
        q_cur = jnp.maximum(q_cur, floor[:, None])
    log_u = -act_dim * jnp.log(2.0)    # log-density of uniform actions in [-1, 1]
    cat = jnp.concatenate([q_rand - log_u, q_next - logp_next, q_cur - logp_cur], axis=-1)
    return jax.scipy.special.logsumexp(cat, axis=-1) - q_data


class CalQLAgent(_Agent):
    def __init__(self, obs_dim: int, act_dim: int, cfg: CalQLConfig, seed: int = 0):
        self.cfg = cfg
        k_actor, k_critic, rng = jax.random.split(jax.random.PRNGKey(seed), 3)
        actor = nets.init_actor(k_actor, obs_dim, act_dim, cfg.actor_hidden, log_std_offset=-1.0)
        critic = nets.init_critics(k_critic, obs_dim, act_dim, cfg.critic_hidden, 2,
                                   layer_norm=False, out_scale=1e-2)
        self._actor_opt, self._critic_opt = optax.adam(cfg.actor_lr), optax.adam(cfg.critic_lr)
        log_temp, log_penalty = jnp.float32(0.0), jnp.float32(1.0)
        self.state = {
            "actor": actor, "critic": critic, "target_critic": critic,
            "log_temp": log_temp, "log_penalty": log_penalty,
            "actor_opt": self._actor_opt.init(actor), "critic_opt": self._critic_opt.init(critic),
            "temp_opt": self._actor_opt.init(log_temp), "penalty_opt": self._critic_opt.init(log_penalty),
            "rng": rng,
        }
        self._update = jax.jit(partial(self._update_fn, cfg, act_dim))

    def _update_fn(self, cfg, act_dim, s, batch):
        """One step on every part. All losses use the parameters from before the step."""
        rng, k_pi, k_backup, k_rand, k_next, k_cur = jax.random.split(s["rng"], 6)
        obs, next_obs, B, n = batch["observations"], batch["next_observations"], len(batch["rewards"]), cfg.n_actions
        dist = nets.actor_dist(s["actor"], obs)
        next_dist = nets.actor_dist(s["actor"], next_obs)

        # Bellman target: best of n policy actions, no entropy term.
        a_backup, _ = nets.sample_tanh_gaussian(k_backup, *next_dist, n)
        next_q = nets.apply_critics(s["target_critic"], next_obs, a_backup).min(0).max(-1)
        target = batch["rewards"] + cfg.discount * batch["masks"] * next_q

        # Actions for the penalty, all scored at the current state.
        a_rand = jax.random.uniform(k_rand, (B, n, act_dim), minval=-1.0, maxval=1.0)
        a_next, logp_next = nets.sample_tanh_gaussian(k_next, *next_dist, n)
        a_cur, logp_cur = nets.sample_tanh_gaussian(k_cur, *dist, n)
        all_actions = jnp.concatenate([batch["actions"][:, None], a_rand, a_next, a_cur], axis=1)
        floor = batch["mc_returns"]
        penalty = jnp.clip(jnp.exp(s["log_penalty"]), 0.0, 1e6)

        def critic_loss(params):
            q = nets.apply_critics(params, obs, all_actions)
            q_data, q_rand, q_next, q_cur = q[..., 0], q[..., 1:1+n], q[..., 1+n:1+2*n], q[..., 1+2*n:]
            bellman = ((q_data - target) ** 2).mean(-1).sum()
            gap = conservative_gap(q_data, q_rand, q_next, q_cur, logp_next, logp_cur,
                                   floor, act_dim, cfg.calibrate).mean(-1)
            loss = bellman + (penalty * cfg.min_q_weight * (gap - cfg.target_action_gap)).sum()
            below = (jnp.concatenate([q_next, q_cur], -1) < floor[:, None]).mean()
            return loss, {"bellman_loss": bellman / 2, "gap": gap.mean(), "q_data": q_data.mean(),
                          "q_policy": q_cur.mean(), "q_random": q_rand.mean(), "below_floor": below}

        c_grads, info = jax.grad(critic_loss, has_aux=True)(s["critic"])
        critic, critic_opt = _step(self._critic_opt, c_grads, s["critic_opt"], s["critic"])

        # The penalty weight grows while the gap is above target and shrinks below it.
        p_grad = -penalty * cfg.min_q_weight * (info["gap"] - cfg.target_action_gap)
        log_penalty, penalty_opt = _step(self._critic_opt, p_grad, s["penalty_opt"], s["log_penalty"])

        temp = jnp.exp(s["log_temp"])

        def actor_loss(params):
            a, logp = nets.sample_tanh_gaussian(k_pi, *nets.actor_dist(params, obs))
            q = nets.apply_critics(s["critic"], obs, a).min(0)
            return (temp * logp - q).mean(), logp.mean()

        a_grads, logp = jax.grad(actor_loss, has_aux=True)(s["actor"])
        actor, actor_opt = _step(self._actor_opt, a_grads, s["actor_opt"], s["actor"])
        t_grad = -(logp - act_dim)     # target entropy = -act_dim
        log_temp, temp_opt = _step(self._actor_opt, t_grad, s["temp_opt"], s["log_temp"])

        info.update(penalty_weight=penalty, temperature=temp, entropy=-logp, floor=floor.mean())
        return {
            "actor": actor, "critic": critic, "log_temp": log_temp, "log_penalty": log_penalty,
            "target_critic": optax.incremental_update(critic, s["target_critic"], cfg.tau),
            "actor_opt": actor_opt, "critic_opt": critic_opt, "temp_opt": temp_opt,
            "penalty_opt": penalty_opt, "rng": rng,
        }, info


# ---------------------------------------------------------------- RLPD


class RLPDAgent(_Agent):
    def __init__(self, obs_dim: int, act_dim: int, cfg: RLPDConfig, seed: int = 0):
        self.cfg = cfg
        k_actor, k_critic, rng = jax.random.split(jax.random.PRNGKey(seed), 3)
        actor = nets.init_actor(k_actor, obs_dim, act_dim, cfg.actor_hidden)
        critic = nets.init_critics(k_critic, obs_dim, act_dim, cfg.critic_hidden, cfg.num_qs, layer_norm=True)
        self._opt = optax.adam(cfg.lr)
        log_temp = jnp.float32(0.0)
        self.state = {
            "actor": actor, "critic": critic, "target_critic": critic, "log_temp": log_temp,
            "actor_opt": self._opt.init(actor), "critic_opt": self._opt.init(critic),
            "temp_opt": self._opt.init(log_temp), "rng": rng,
        }
        self._update = jax.jit(partial(self._update_fn, cfg, act_dim))

    def _update_fn(self, cfg, act_dim, s, batch):
        rng, k_next, k_subset, k_pi = jax.random.split(s["rng"], 4)
        obs, next_obs = batch["observations"], batch["next_observations"]

        a_next, _ = nets.sample_tanh_gaussian(k_next, *nets.actor_dist(s["actor"], next_obs))
        next_qs = nets.apply_critics(s["target_critic"], next_obs, a_next)
        subset = jax.random.choice(k_subset, cfg.num_qs, (cfg.num_min_qs,), replace=False)
        target = batch["rewards"] + cfg.discount * batch["masks"] * next_qs[subset].min(0)

        def critic_loss(params):
            q = nets.apply_critics(params, obs, batch["actions"])
            return ((q - target) ** 2).mean(), q.mean()

        (bellman, q_data), c_grads = jax.value_and_grad(critic_loss, has_aux=True)(s["critic"])
        critic, critic_opt = _step(self._opt, c_grads, s["critic_opt"], s["critic"])
        temp = jnp.exp(s["log_temp"])

        def actor_loss(params):
            a, logp = nets.sample_tanh_gaussian(k_pi, *nets.actor_dist(params, obs))
            q = nets.apply_critics(critic, obs, a).mean(0)
            return (temp * logp - q).mean(), (logp.mean(), q.mean())

        a_grads, (logp, q_policy) = jax.grad(actor_loss, has_aux=True)(s["actor"])
        actor, actor_opt = _step(self._opt, a_grads, s["actor_opt"], s["actor"])
        t_grad = temp * (-logp + act_dim / 2)     # target entropy = -act_dim / 2
        log_temp, temp_opt = _step(self._opt, t_grad, s["temp_opt"], s["log_temp"])

        info = {"bellman_loss": bellman, "q_data": q_data, "q_policy": q_policy,
                "temperature": temp, "entropy": -logp}
        return {
            "actor": actor, "critic": critic, "log_temp": log_temp,
            "target_critic": optax.incremental_update(critic, s["target_critic"], cfg.tau),
            "actor_opt": actor_opt, "critic_opt": critic_opt, "temp_opt": temp_opt, "rng": rng,
        }, info
