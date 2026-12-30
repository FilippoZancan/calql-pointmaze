# calql-pointmaze

**Cal-QL** ([Nakamoto et al., 2023](https://arxiv.org/abs/2303.05479)) on **PointMaze**, small enough for a laptop CPU. It compares four methods on the same maze:

| Method | Offline phase | Online phase |
|---|---|---|
| `calql` | conservative training with the return floor | same, on half dataset and half new samples |
| `cql` | the same code without the floor | same |
| `rlpd` | none | SAC with LayerNorm critics, on half dataset and half new samples |
| `online` | none | the RLPD agent without the dataset |

The question behind Cal-QL: after offline training, CQL's Q-values are too low, so the first online experience looks better than it is and the policy unlearns what it knew. Cal-QL stops pushing a Q-value down once it is below the return the dataset really achieved from that state (the *floor*). In the code this is the `jnp.maximum` pair in `conservative_gap` in [`calql/agents.py`](calql/agents.py).

## Setup

In a fresh environment (Windows, Linux or Mac):

```bash
conda create -n calql-pointmaze python=3.11 -y
conda activate calql-pointmaze
git clone -b main https://github.com/FilippoZancan/calql-pointmaze.git
cd calql-pointmaze
pip install -r requirements.txt
python -m pytest tests -q
```

The Minari datasets (1M steps each) download by themselves on first use.

## Run it

Same commands in PowerShell, Anaconda Prompt or a Linux shell. **Each step is worth doing only if the one before looks right.**

```bash
# 1. Does everything work? Tiny runs, results mean nothing.
python scripts/sweep.py --preset smoke
python scripts/analyze.py --results_dir results/smoke

# 2. Small maze, all four methods, 1 seed, 10k offline updates + 10k online steps.
python scripts/sweep.py --preset umaze
python scripts/analyze.py --results_dir results/umaze_critic4

# 3. Medium maze, Cal-QL and RLPD, 1 seed, 50k + 50k.
python scripts/sweep.py --preset pilot
python scripts/analyze.py --results_dir results/medium_critic4

# 4. Medium maze, all four methods, 3 seeds. Skips the two runs from step 3.
python scripts/sweep.py
python scripts/analyze.py --results_dir results/medium_critic4
```

Measured on one cloud core per run, and a rough guess for a laptop at about 3 times slower:

| | One cloud core | Laptop (guess) |
|---|---|---|
| One Cal-QL or CQL run on Medium (50k + 50k) | 2 h 45 min | 8 to 9 h |
| One RLPD or online-only run on Medium | 12 min | 40 min |
| Step 2, the whole UMaze check, 2 runs at a time | 40 min | 2 h |
| Step 4, all 12 runs, 3 at a time | 6 h | 18 to 20 h |

### Large with weaker data

Minari's data comes from a planner that nearly always reaches the goal, and on it CQL never gets worse online, which is the problem Cal-QL is built to fix. This preset trains on data from an agent that gets lost: at each cell it walks to a random neighbour with probability 0.7, so only about half of its episodes reach the goal, after long detours. The data is generated once, in a few minutes, and kept in `data/`.

```bash
python scripts/sweep.py --preset weak --seeds 0     # one seed of each method first
python scripts/analyze.py --results_dir results/large_weak
python scripts/sweep.py --preset weak               # the other two seeds
```

Compare with [the same maze on Minari's data](#first-results). For other data, change `--wander` (0 is a good planner, 1 ignores the goal) together with `--results_dir`.

### Time and options

**Too slow for your laptop?** The small critic is about 3 times faster, at the cost of much worse results on Large (see [below](#the-critic-size-matters-most)):

```bash
python scripts/sweep.py --critic_hidden 256 256 --results_dir results/medium_critic2
```

With 10 sampled actions instead of 4, Cal-QL and CQL runs take about 3 times longer.

To estimate a run's total time, open its log after the line `offline 5000` and multiply the minutes shown there by 20.

If a sweep is interrupted, run the same command again: finished runs are skipped, and a run that was cut off starts over. Add `--workers 3` to choose how many runs go at once. To follow a run, open its file in `<results_dir>/logs`.

Any other flag goes to `train.py` (`python scripts/train.py --help`). **Use a new `--results_dir` when you change a setting**, because run names only hold the maze, method and seed:

```bash
python scripts/sweep.py --n_actions 10 --results_dir results/medium_10actions
python scripts/sweep.py --methods calql cql --target_action_gap 3 --results_dir results/medium_gap3
python scripts/sweep.py --maze large --results_dir results/large
python scripts/sweep.py --goal random --results_dir results/medium_random_goal
```

To make Cal-QL and CQL less conservative, raise `--target_action_gap`. `--min_q_weight` has little effect, because the penalty weight is tuned automatically to reach that gap.

## What you get

In `<results_dir>/analysis`: `summary.md` (start here), `success.png`, `diagnostics.png` and `runs.csv`.

* **Success before online / at the end / lowest online.** Cal-QL's claim is about the middle of the story: no drop when online training starts.
* **Regret:** 1 minus the mean success rate over online training, the paper's measure. Lower is better.
* **Steps per episode:** separates methods once they all reach the goal.
* **Policy actions below the floor:** how often the floor is active. Near 0 means Cal-QL is behaving exactly like CQL.

## First results

Run in the cloud with 3 seeds and the default settings (4-layer critic). The datasets were regenerated with Minari's own script, because the originals could not be downloaded there, so expect small differences from your own runs.

**Medium** ([all files](results/cloud_medium_critic4))

| Method | Before online | At the end | Regret | Steps per episode at the end |
|---|---|---|---|---|
| Cal-QL | 93% ± 12 | 100% ± 0 | 0.02 ± 0.04 | 189 ± 38 |
| CQL | 100% ± 0 | 100% ± 0 | 0.00 ± 0.00 | 112 ± 21 |
| RLPD | 0% | 94% ± 10 | 0.41 ± 0.04 | 131 ± 36 |
| Online only | 0% | 99% ± 2 | 0.41 ± 0.07 | 123 ± 9 |

![Success rate on Medium](results/cloud_medium_critic4/analysis/success.png)

**Large** ([all files](results/cloud_large_critic4))

| Method | Before online | At the end | Regret |
|---|---|---|---|
| Cal-QL | 63% ± 24 | 64% ± 18 | 0.34 ± 0.17 |
| CQL | 80% ± 13 | **91%** ± 4 | **0.10** ± 0.02 |
| RLPD | 2% ± 3 | 73% ± 6 | 0.53 ± 0.08 |
| Online only | 2% ± 3 | 34% ± 28 | 0.86 ± 0.13 |

![Success rate on Large with the 4-layer critic](results/cloud_large_critic4/analysis/success.png)

### The critic size matters most

Large again, changing one setting at a time. Values are success before online training / at the end:

| Setting | Cal-QL | CQL | Seeds |
|---|---|---|---|
| Start: 2-layer critic, 4 sampled actions, 50k offline updates | 12% / 46% | 53% / 48% | 3 |
| 10 sampled actions ([files](results/cloud_large_10actions)) | 55% / 8% | 60% / 23% | 1 |
| 150k offline updates ([files](results/cloud_large_150k)) | 65% / 65% | - | 1 |
| **4-layer critic, now the default** ([files](results/cloud_large_critic4)) | **63% / 64%** | **80% / 91%** | 3 |

### Earlier results with the 2-layer critic

These runs used `--critic_hidden 256 256`, the default until 30 December 2026. Medium, 3 seeds ([all files](results/cloud_medium)):

| Method | Before online | At the end | Regret |
|---|---|---|---|
| Cal-QL | 75% ± 10 | 78% ± 13 | **0.23** ± 0.12 |
| CQL | 47% ± 20 | 82% ± 2 | 0.26 ± 0.10 |
| RLPD | 0% | 93% ± 13 | 0.43 ± 0.02 |
| Online only | 0% | **97%** ± 6 | 0.46 ± 0.13 |

![Success rate on Medium](results/cloud_medium/analysis/success.png)

The same on Large, 3 seeds ([all files](results/cloud_large)):

| Method | Before online | At the end | Regret |
|---|---|---|---|
| Cal-QL | 12% ± 8 | 46% ± 15 | 0.71 ± 0.14 |
| CQL | 53% ± 15 | 48% ± 8 | **0.49** ± 0.08 |
| RLPD | 2% ± 3 | **71%** ± 16 | 0.54 ± 0.04 |
| Online only | 2% ± 3 | 24% ± 29 | 0.87 ± 0.16 |

![Success rate on Large](results/cloud_large/analysis/success.png)

## Settings, and what differs from the paper

Kept from the authors' [AntMaze script](https://github.com/nakamotoo/Cal-QL/blob/main/scripts/run_antmaze.sh): 4 × 256 critic, penalty weight 5 tuned to an action gap of 0.8, maximum over sampled actions in the target, no entropy term in the target, discount 0.99, learning rates 1e-4 (actor) and 3e-4 (critic), batch size 256, half offline samples online, 1 update per step, reward × 10 − 5.

| | Paper (AntMaze) | Here |
|---|---|---|
| Offline updates + online steps | 1M + 1M | **50k + 50k** |
| Sampled actions in the penalty | 10 | **4** (`--n_actions`) |
| Seeds | 6 | **3** |
| RLPD | 10 critics, 20 updates per step | **2 critics, 1 update per step**, same as the others |

RLPD is therefore a cut-down version and not the paper's strongest baseline. Its target uses one randomly picked critic and no entropy term, as in RLPD's own AntMaze settings. It and `online` begin with 5,000 random steps.

All methods share one loop, taken from the authors' code: play a whole episode, then do as many updates as it had steps. The floor of an online step needs the finished episode.

## PointMaze details that matter

* **The goal ends the episode, everywhere.** Minari marks it only as a cut-off, and its env keeps running. Here it is a true ending in the data, the env and the floor.
* **Failed episodes get a floor of −500**, the return of −5 per step forever. In the datasets practically every episode succeeds, so this is mostly about online data.
* **The goal is part of the input**, because it changes between episodes: `x, y, vx, vy, goal_x, goal_y`.
* **Stale goals are fixed.** The first observation of each Minari episode still shows the previous goal, since the collector picks the new one a step later. The loader uses the episode's real goal throughout.
* **Evaluation follows Minari's own evaluation maps:** one fixed goal and random starts, 300 steps on UMaze and 600 on Medium. Online training uses the same. `--goal random` draws a new goal every episode instead. Each evaluation is 20 episodes with the mean action, from the same 20 starts every time.
* **The data is good.** It comes from a path planner with noise on its actions, not from weak agents.

## Layout

```
calql/      agents.py (Cal-QL, CQL, RLPD), networks.py, data.py (env, dataset, floor), weak_data.py, replay.py
scripts/    train.py (one run), sweep.py (many runs), analyze.py (tables and plots)
tests/      unit tests, plus a short run of each method on a tiny dataset made on the spot
```
