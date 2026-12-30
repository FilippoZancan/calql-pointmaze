import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from calql import data as D  # noqa: E402
from calql import networks as nets  # noqa: E402
from calql import weak_data  # noqa: E402
from calql.agents import CalQLAgent, CalQLConfig, RLPDAgent, RLPDConfig, conservative_gap  # noqa: E402
from calql.replay import ReplayBuffer, sample_batch  # noqa: E402


# ---------------------------------------------------------------- data


def minari_style_episode(T=4, reach=True):
    """T+1 observations whose first goal is stale, reward 1 on the last step."""
    observation = np.arange((T + 1) * 4, dtype=float).reshape(T + 1, 4)
    goal = np.tile([7.0, 8.0], (T + 1, 1))
    goal[0] = [-1.0, -1.0]
    rewards = np.zeros(T)
    if reach:
        rewards[-1] = 1.0
    return observation, goal, np.ones((T, 2)), rewards


def test_goal_ends_the_episode_and_the_return():
    ep = D.episode_to_transitions(*minari_style_episode(), discount=0.5)
    assert ep["rewards"].tolist() == [-5, -5, -5, 5]
    assert ep["masks"].tolist() == [1, 1, 1, 0]
    assert ep["mc_returns"].tolist() == pytest.approx([-5 - 2.5 - 1.25 + 0.625, -5 - 2.5 + 1.25, -5 + 2.5, 5])


def test_episode_that_misses_the_goal_gets_the_failure_floor():
    ep = D.episode_to_transitions(*minari_style_episode(reach=False), discount=0.99)
    assert ep["masks"].tolist() == [1, 1, 1, 1]
    assert ep["mc_returns"] == pytest.approx(np.full(4, -500.0))


def test_stale_first_goal_is_replaced():
    ep = D.episode_to_transitions(*minari_style_episode(), discount=0.99)
    assert (ep["observations"][:, 4:] == [7, 8]).all()
    assert (ep["next_observations"][:, 4:] == [7, 8]).all()
    assert (ep["observations"][1:] == ep["next_observations"][:-1]).all()


@pytest.mark.parametrize("maze", list(D.MAZES))
def test_env_ends_at_the_goal(maze):
    env = D.make_env(maze)
    obs, _ = env.reset(seed=0)
    base = env.unwrapped
    base.point_env.set_state(base.goal - np.array([0.1, 0.0]), np.zeros(2))
    obs, r, terminated, truncated, _ = env.step(np.zeros(2, np.float32))
    assert (r, terminated, truncated) == (1.0, True, False)
    assert D.flatten_obs(obs).shape == (D.OBS_DIM,)
    assert env.spec.max_episode_steps == D.MAZES[maze]["max_episode_steps"]


def test_batches_mix_the_two_sources():
    def buf(value, n=50):
        shapes = {"observations": (n, 6), "next_observations": (n, 6), "actions": (n, 2)}
        keys = ("observations", "actions", "rewards", "next_observations", "masks", "mc_returns")
        return ReplayBuffer.from_transitions({k: np.full(shapes.get(k, (n,)), value, np.float32) for k in keys})

    rng = np.random.default_rng(0)
    assert sample_batch(buf(1), buf(0), 100, 0.25, rng)["rewards"].sum() == 75
    assert sample_batch(None, buf(0), 100, 0.25, rng)["rewards"].sum() == 0
    assert sample_batch(buf(1), None, 100, 0.25, rng)["rewards"].sum() == 100


def test_wandering_makes_the_data_worse():
    good, good_info = weak_data.collect("umaze", 0.0, 3000, 0.99)
    _, lost_info = weak_data.collect("umaze", 1.0, 3000, 0.99)
    assert good_info["episodes_reaching_goal"] == good_info["n_episodes"]
    assert lost_info["mean_mc_return"] < good_info["mean_mc_return"]
    assert (good["mc_returns"][good["masks"] == 0] == 5).all()


# -------------------------------------------------------------- agents


def random_batch(n=32, floor=-3.0):
    r = np.random.default_rng(0)
    return {"observations": r.normal(size=(n, 6)).astype(np.float32),
            "next_observations": r.normal(size=(n, 6)).astype(np.float32),
            "actions": r.uniform(-1, 1, (n, 2)).astype(np.float32),
            "rewards": np.full(n, -5, np.float32), "masks": np.ones(n, np.float32),
            "mc_returns": np.full(n, floor, np.float32)}


def test_critic_with_many_actions_matches_one_at_a_time():
    key = jax.random.PRNGKey(0)
    for layer_norm in (False, True):
        params = nets.init_critics(key, 6, 2, (32, 32), 2, layer_norm)
        obs, act = jax.random.normal(key, (5, 6)), jax.random.uniform(key, (5, 3, 2))
        many = nets.apply_critics(params, obs, act)
        single = jnp.stack([nets.apply_critics(params, obs, act[:, i]) for i in range(3)], -1)
        plain = nets.apply_mlp(params[0], jnp.concatenate([obs, act[:, 0]], -1))[:, 0]
        assert np.allclose(many, single, atol=1e-5)
        assert np.allclose(many[0, :, 0], plain, atol=1e-5)


def test_tanh_gaussian_log_prob_integrates_to_one():
    mean, log_std = jnp.array([[0.3]]), jnp.array([[-0.5]])
    a, logp = nets.sample_tanh_gaussian(jax.random.PRNGKey(0), mean, log_std, 200_000)
    # E[1/p(a)] over a ~ p equals the volume of the action space, here 2.
    inside = np.abs(np.asarray(a[..., 0])) < 0.9
    assert np.exp(-np.asarray(logp))[inside].sum() / inside.size == pytest.approx(1.8, rel=0.02)


def test_floor_stops_the_push_down_only_for_calql():
    """Below the floor, policy Q-values get no gradient in Cal-QL but do in CQL."""
    q_data, q_rand = jnp.zeros((2, 4)), jnp.zeros((2, 4, 3))
    logp, floor = jnp.zeros((4, 3)), jnp.zeros(4)

    def grad(q_value, calibrate):
        f = lambda q: conservative_gap(q_data, q_rand, q, q, logp, logp, floor, 2, calibrate).sum()  # noqa: E731
        return np.abs(jax.grad(f)(jnp.full((2, 4, 3), q_value))).sum()

    assert grad(-1.0, calibrate=True) == 0
    assert grad(-1.0, calibrate=False) > 0
    assert grad(1.0, calibrate=True) == pytest.approx(grad(1.0, calibrate=False))


def test_calql_equals_cql_when_the_floor_is_out_of_reach():
    states = []
    for calibrate in (True, False):
        agent = CalQLAgent(6, 2, CalQLConfig(calibrate=calibrate, critic_hidden=(16, 16), actor_hidden=(16, 16)))
        for _ in range(3):
            agent.update(random_batch(floor=-1e6))
        states.append(jax.tree_util.tree_leaves(agent.state["critic"]))
    assert all(np.array_equal(a, b) for a, b in zip(*states))


@pytest.mark.parametrize("agent", [
    CalQLAgent(6, 2, CalQLConfig(critic_hidden=(32, 32), actor_hidden=(32, 32), critic_lr=3e-3, min_q_weight=0.0)),
    RLPDAgent(6, 2, RLPDConfig(critic_hidden=(32, 32), actor_hidden=(32, 32), lr=3e-3)),
])
def test_critic_learns_terminal_rewards(agent):
    batch = random_batch()
    batch["masks"][:] = 0.0
    for _ in range(600):
        info = agent.update(batch)
    assert float(info["q_data"]) == pytest.approx(-5.0, abs=0.3)


# ---------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    """A small stand-in for the Minari UMaze dataset, made with Minari's own collector
    in the same way as the real one, so no download is needed."""
    import gymnasium as gym
    import gymnasium_robotics
    import minari

    root = tmp_path_factory.mktemp("minari")
    os.environ["MINARI_DATASETS_PATH"] = str(root)
    gym.register_envs(gymnasium_robotics)

    class EndAtGoal(minari.StepDataCallback):
        def __call__(self, env, **kwargs):
            step = super().__call__(env, **kwargs)
            if step["info"]["success"]:
                step["truncated"] = True
            return step

    env = gym.make("PointMaze_UMaze-v3", continuing_task=True, reset_target=True, max_episode_steps=10**6)
    collector = minari.DataCollector(env, step_data_callback=EndAtGoal)
    obs, _ = collector.reset(seed=0)
    noise = np.random.default_rng(0)
    for _ in range(3000):    # head straight for the goal: enough to reach some
        a = 10 * (obs["desired_goal"] - obs["achieved_goal"]) - obs["observation"][2:]
        a = np.clip(a + noise.normal(size=2), -1, 1).astype(np.float32)
        obs, *_ = collector.step(a)
        if noise.random() < 0.02:
            base = env.unwrapped
            base.goal = base.add_xy_position_noise(base.generate_target_goal())
    collector.create_dataset(D.MAZES["umaze"]["dataset"], eval_env="PointMaze_UMaze-v3", algorithm_name="test",
                             author="test", author_email="test@example.com", code_permalink="test",
                             description="test")
    return root


def test_dataset_loads_through_minari(tiny_dataset):
    data, info = D.load_offline("umaze", 0.99)
    assert info["n_transitions"] <= 3000 and 0 < info["episodes_reaching_goal"] <= info["n_episodes"]
    assert (data["masks"] == 0).sum() == (data["rewards"] == 5).sum() == info["episodes_reaching_goal"]
    # At a goal ending the point really is next to the goal we attached.
    end = data["next_observations"][data["masks"] == 0]
    assert np.linalg.norm(end[:, :2] - end[:, 4:], axis=1).max() <= 0.45 + 1e-5


@pytest.mark.parametrize("method", ["calql", "cql", "rlpd", "online"])
def test_a_short_run_writes_its_results(tiny_dataset, tmp_path, method):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--method", method, "--maze", "umaze",
           "--offline_updates", "20", "--online_steps", "40", "--start_steps", "10", "--eval_episodes", "2",
           "--offline_eval_every", "10", "--online_eval_every", "20", "--log_every", "10",
           "--results_dir", str(tmp_path)]
    env = {**os.environ, "MINARI_DATASETS_PATH": str(tiny_dataset)}
    subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
    run = tmp_path / f"umaze_{method}_s0"
    final = json.loads((run / "final.json").read_text())
    assert 0 <= final["regret"] <= 1
    rows = list(csv.DictReader(open(run / "eval.csv")))
    offline = [("offline", 0), ("offline", 10)] if method in ("calql", "cql") else []
    assert [(r["phase"], int(r["step"])) for r in rows] == offline + [("online", 0), ("online", 20), ("online", 40)]
