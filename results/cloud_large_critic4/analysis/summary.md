# PointMaze large, fixed goal

Mean ± standard deviation over seeds.

| Method | Seeds | Success before online | Success at the end | Lowest online | Regret | Steps per episode at the end |
|---|---|---|---|---|---|---|
| Cal-QL | 3 | 63% ± 24 | 64% ± 18 | 57% ± 20 | 0.34 ± 0.17 | 407 ± 123 |
| CQL | 3 | 80% ± 13 | 91% ± 4 | 82% ± 3 | 0.10 ± 0.02 | 242 ± 27 |
| RLPD | 3 | 2% ± 3 | 73% ± 6 | - | 0.53 ± 0.08 | 326 ± 48 |
| Online only | 3 | 2% ± 3 | 34% ± 28 | - | 0.86 ± 0.13 | 607 ± 163 |

* **Success before online:** right after offline training for Cal-QL and CQL, an untrained agent for the others.
* **Success at the end:** mean of the last three evaluations.
* **Lowest online:** worst evaluation during online training. A value far below the first column is the drop that Cal-QL is meant to prevent. Only for the two methods that train offline first.
* **Regret:** 1 minus the mean success rate over online training. Lower is better, 0 is perfect.
* **Steps per episode:** still separates methods once they all succeed. A failed episode counts as the time limit.
* Each evaluation is 20 episodes, so one success rate moves in steps of 5 points.

![Success rate](success.png)

![Diagnostics](diagnostics.png)
