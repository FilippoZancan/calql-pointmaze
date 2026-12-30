# PointMaze medium, fixed goal

Mean ± standard deviation over seeds.

| Method | Seeds | Success before online | Success at the end | Lowest online | Regret | Steps per episode at the end |
|---|---|---|---|---|---|---|
| Cal-QL | 3 | 93% ± 12 | 100% ± 0 | 97% ± 6 | 0.02 ± 0.04 | 189 ± 38 |
| CQL | 3 | 100% ± 0 | 100% ± 0 | 100% ± 0 | 0.00 ± 0.00 | 112 ± 21 |
| RLPD | 3 | 0% ± 0 | 94% ± 10 | - | 0.41 ± 0.04 | 131 ± 36 |
| Online only | 3 | 0% ± 0 | 99% ± 2 | - | 0.41 ± 0.07 | 123 ± 9 |

* **Success before online:** right after offline training for Cal-QL and CQL, an untrained agent for the others.
* **Success at the end:** mean of the last three evaluations.
* **Lowest online:** worst evaluation during online training. A value far below the first column is the drop that Cal-QL is meant to prevent. Only for the two methods that train offline first.
* **Regret:** 1 minus the mean success rate over online training. Lower is better, 0 is perfect.
* **Steps per episode:** still separates methods once they all succeed. A failed episode counts as the time limit.
* Each evaluation is 20 episodes, so one success rate moves in steps of 5 points.

![Success rate](success.png)

![Diagnostics](diagnostics.png)
