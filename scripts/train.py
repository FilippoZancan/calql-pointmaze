"""One run of one method on one maze.

    python scripts/train.py --method calql --maze medium --seed 0

Methods: calql, cql (same code without the return floor), rlpd, online (no data).
Cal-QL and CQL first train on the dataset alone, then online. RLPD and online
start directly in the maze.

Writes <results_dir>/<run_name>/: config.json, eval.csv (success rate over
time), episodes.csv (each training episode), losses.csv, final.json (written
last, so it marks a finished run).
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time

# One thread per run: the sweep runs several side by side. Must be set before jax loads.
# Current JAX sizes its thread pool from NPROC and ignores the XLA flags; older versions use the flags.
if "--multi_thread" not in sys.argv:
    os.environ["NPROC"] = "1"
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from calql import data as D  # noqa: E402
from calql import weak_data  # noqa: E402
from calql.agents import CalQLAgent, CalQLConfig, RLPDAgent, RLPDConfig  # noqa: E402
from calql.replay import ReplayBuffer, sample_batch  # noqa: E402

METHODS = ("calql", "cql", "rlpd", "online")


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", default="calql", choices=METHODS)
    p.add_argument("--maze", default="medium", choices=list(D.MAZES))
    p.add_argument("--goal", default="fixed", choices=["fixed", "random"],
                   help="online and evaluation goal: Minari's fixed evaluation goal, or a new one each episode")
    p.add_argument("--wander", type=float, default=None,
                   help="train on generated data from an agent that gets lost with this probability at each cell, "
                        "0 to 1, instead of Minari's data (see calql/weak_data.py)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--offline_updates", type=int, default=50_000, help="Cal-QL and CQL only (paper: 1M)")
    p.add_argument("--online_steps", type=int, default=50_000, help="environment steps (paper: 1M)")
    p.add_argument("--utd", type=int, default=1, help="updates per online environment step")
    p.add_argument("--start_steps", type=int, default=5_000,
                   help="RLPD and online only: steps with random actions before learning starts")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--offline_ratio", type=float, default=0.5, help="share of dataset samples in online batches")
    p.add_argument("--n_actions", type=int, default=4, help="sampled actions in the CQL penalty (paper: 10)")
    p.add_argument("--min_q_weight", type=float, default=5.0)
    p.add_argument("--target_action_gap", type=float, default=0.8)
    p.add_argument("--discount", type=float, default=0.99)
    p.add_argument("--critic_hidden", type=int, nargs="+", default=[256, 256, 256, 256],
                   help="256 256 is about 3 times faster for Cal-QL and CQL, but much worse on Large")
    p.add_argument("--actor_hidden", type=int, nargs="+", default=[256, 256])
    p.add_argument("--num_qs", type=int, default=2, help="RLPD and online only (paper: 10)")
    p.add_argument("--num_min_qs", type=int, default=1, help="RLPD and online only")
    p.add_argument("--eval_episodes", type=int, default=20)
    p.add_argument("--offline_eval_every", type=int, default=5_000)
    p.add_argument("--online_eval_every", type=int, default=2_500)
    p.add_argument("--log_every", type=int, default=1_000)
    p.add_argument("--results_dir", default="results/default")
    p.add_argument("--multi_thread", action="store_true", help="let this run use every core")
    return p.parse_args(argv)


def run_name(maze, method, seed):
    return f"{maze}_{method}_s{seed}"


class Evaluator:
    """Plays the mean action from a fixed set of starts. The starts depend only
    on the seed, so every method and every evaluation faces the same ones."""

    def __init__(self, maze, goal, episodes, seed, discount):
        self.envs = [D.make_env(maze, goal) for _ in range(episodes)]
        self.seeds = [10_000 + 1_000 * seed + i for i in range(episodes)]
        self.discount = discount

    def __call__(self, agent):
        n = len(self.envs)
        obs = np.stack([D.flatten_obs(e.reset(seed=s)[0]) for e, s in zip(self.envs, self.seeds)])
        live, success = np.ones(n, bool), np.zeros(n, bool)
        length, ret, t = np.zeros(n), np.zeros(n), 0
        while live.any():
            actions = agent.eval_actions(obs)   # all episodes in one batch
            for i in np.flatnonzero(live):
                o, r, terminated, truncated, _ = self.envs[i].step(actions[i])
                obs[i] = D.flatten_obs(o)
                ret[i] += self.discount ** t * float(D.scale_reward(r))
                length[i] += 1
                success[i] = terminated
                live[i] = not (terminated or truncated)
            t += 1
        # Same convention as the return floor: a failed episode fails forever.
        ret = np.where(success, ret, D.failure_return(self.discount))
        return {"success_rate": success.mean(), "episode_length": length.mean(), "discounted_return": ret.mean()}


def collect_episode(env, act, discount):
    """One episode in the replay buffer's format, with its return floor."""
    o, _ = env.reset()
    obs, actions, rewards = [D.flatten_obs(o)], [], []
    terminated = truncated = False
    while not (terminated or truncated):
        a = act(obs[-1])
        o, r, terminated, truncated, _ = env.step(a)
        obs.append(D.flatten_obs(o))
        actions.append(a)
        rewards.append(r)
    obs, r = np.stack(obs), D.scale_reward(rewards)
    masks = np.ones(len(r), np.float32)
    masks[-1] = 0.0 if terminated else 1.0      # the time limit is not an ending
    return {"observations": obs[:-1], "next_observations": obs[1:],
            "actions": np.clip(np.stack(actions), -D.ACTION_CLIP, D.ACTION_CLIP).astype(np.float32),
            "rewards": r, "masks": masks, "mc_returns": D.mc_returns(r, terminated, discount)}, terminated


class CSVLog:
    def __init__(self, path, fields):
        self.f = open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, fields, restval="")
        self.w.writeheader()

    def add(self, **row):
        self.w.writerow({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in row.items()})
        self.f.flush()


LOSS_FIELDS = ["phase", "step", "bellman_loss", "gap", "q_data", "q_policy", "q_random", "floor",
               "below_floor", "penalty_weight", "temperature", "entropy"]


def main(argv=None):
    args = get_args(argv)
    conservative = args.method in ("calql", "cql")
    if not conservative:
        args.offline_updates = 0
    name = run_name(args.maze, args.method, args.seed)
    out = os.path.join(args.results_dir, name)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)

    offline, data_info = None, {}
    if args.method != "online":
        if args.wander is None:
            transitions, data_info = D.load_offline(args.maze, args.discount)
        else:
            transitions, data_info = weak_data.load(args.maze, args.wander, args.discount)
        offline = ReplayBuffer.from_transitions(transitions)
        print(f"[{name}] dataset: {data_info}", flush=True)

    shared = dict(actor_hidden=tuple(args.actor_hidden), critic_hidden=tuple(args.critic_hidden),
                  discount=args.discount)
    if conservative:
        agent = CalQLAgent(D.OBS_DIM, D.ACT_DIM, CalQLConfig(
            calibrate=args.method == "calql", n_actions=args.n_actions, min_q_weight=args.min_q_weight,
            target_action_gap=args.target_action_gap, **shared), args.seed)
    else:
        agent = RLPDAgent(D.OBS_DIM, D.ACT_DIM, RLPDConfig(
            num_qs=args.num_qs, num_min_qs=args.num_min_qs, **shared), args.seed)

    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**vars(args), "run_name": name, "dataset": data_info}, f, indent=2)

    rng = np.random.default_rng(args.seed)
    evaluator = Evaluator(args.maze, args.goal, args.eval_episodes, args.seed, args.discount)
    eval_log = CSVLog(os.path.join(out, "eval.csv"),
                      ["phase", "step", "success_rate", "episode_length", "discounted_return"])
    episode_log = CSVLog(os.path.join(out, "episodes.csv"), ["step", "length", "success"])
    loss_log = CSVLog(os.path.join(out, "losses.csv"), LOSS_FIELDS)
    history, t0 = [], time.time()

    def evaluate(phase, step):
        m = {k: float(v) for k, v in evaluator(agent).items()}
        history.append((phase, step, m["success_rate"]))
        eval_log.add(phase=phase, step=step, **m)
        print(f"[{name}] {phase} {step}: success {m['success_rate']:.0%}, "
              f"{m['episode_length']:.0f} steps per episode ({(time.time() - t0) / 60:.1f} min)", flush=True)

    def log_losses(phase, step, info):
        info = {k: float(v) for k, v in info.items()}
        if not np.isfinite(info["bellman_loss"]):
            raise FloatingPointError(f"{name} diverged at {phase} step {step}")
        loss_log.add(phase=phase, step=step, **info)

    # ------------------------------------------------------- offline phase
    for step in range(1, args.offline_updates + 1):
        if step == 1:
            evaluate("offline", 0)
        info = agent.update(sample_batch(None, offline, args.batch_size, 1.0, rng))
        if step % args.log_every == 0:
            log_losses("offline", step, info)
        if step % args.offline_eval_every == 0 and step < args.offline_updates:
            evaluate("offline", step)
    offline_minutes = (time.time() - t0) / 60

    # -------------------------------------------------------- online phase
    # As in the authors' code: play one whole episode, then train for as many
    # steps as it lasted. `step` counts environment steps that have been trained on.
    env = D.make_env(args.maze, args.goal)
    env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    online = ReplayBuffer(D.OBS_DIM, D.ACT_DIM, args.online_steps + D.MAZES[args.maze]["max_episode_steps"])
    start_steps = 0 if conservative else args.start_steps
    step, info = 0, None
    evaluate("online", 0)       # for Cal-QL and CQL: the result of offline training
    while step < args.online_steps:
        random_phase = online.size < start_steps
        act = (lambda o: env.action_space.sample()) if random_phase else agent.sample_action
        episode, success = collect_episode(env, act, args.discount)
        online.add_episode(episode)
        episode_log.add(step=online.size, length=len(episode["rewards"]), success=int(success))
        for _ in range(len(episode["rewards"])):
            step += 1
            if not random_phase:
                for _ in range(args.utd):
                    info = agent.update(sample_batch(online, offline, args.batch_size, args.offline_ratio, rng))
            if step % args.log_every == 0 and info is not None:
                log_losses("online", step, info)
            if step % args.online_eval_every == 0:
                evaluate("online", step)
            if step == args.online_steps:
                break

    scores = np.array([s for phase, _, s in history if phase == "online"])
    final = {
        "run_name": name, "wall_minutes": (time.time() - t0) / 60, "offline_minutes": offline_minutes,
        "success_before_online": float(scores[0]), "success_final": float(scores[-3:].mean()),
        "regret": float(1.0 - scores[1:].mean()) if len(scores) > 1 else None,
    }
    with open(os.path.join(out, "final.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(f"[{name}] done: {final}", flush=True)


if __name__ == "__main__":
    main()
