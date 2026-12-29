# PointMaze large, fixed goal

Mean ± standard deviation over seeds.

| Method | Seeds | Success before online | Success at the end | Lowest online | Regret | Steps per episode at the end |
|---|---|---|---|---|---|---|
| Cal-QL | 3 | 12% ± 8 | 46% ± 15 | 5% ± 5 | 0.71 ± 0.14 | 573 ± 75 |
| CQL | 3 | 53% ± 15 | 48% ± 8 | 40% ± 10 | 0.49 ± 0.08 | 499 ± 50 |
| RLPD | 3 | 2% ± 3 | 71% ± 16 | - | 0.54 ± 0.04 | 357 ± 98 |
| Online only | 3 | 2% ± 3 | 24% ± 29 | - | 0.87 ± 0.16 | 646 ± 196 |

* **Success before online:** right after offline training for Cal-QL and CQL, an untrained agent for the others.
* **Success at the end:** mean of the last three evaluations.
* **Lowest online:** worst evaluation during online training. A value far below the first column is the drop that Cal-QL is meant to prevent. Only for the two methods that train offline first.
* **Regret:** 1 minus the mean success rate over online training. Lower is better, 0 is perfect.
* **Steps per episode:** still separates methods once they all succeed. A failed episode counts as the time limit.
* Each evaluation is 20 episodes, so one success rate moves in steps of 5 points.

![Success rate](success.png)

![Diagnostics](diagnostics.png)
