# PointMaze medium, fixed goal

Mean ± standard deviation over seeds.

| Method | Seeds | Success before online | Success at the end | Lowest online | Regret | Steps per episode at the end |
|---|---|---|---|---|---|---|
| Cal-QL | 3 | 75% ± 10 | 78% ± 13 | 67% ± 10 | 0.23 ± 0.12 | 278 ± 60 |
| CQL | 3 | 47% ± 20 | 82% ± 2 | 50% ± 18 | 0.26 ± 0.10 | 220 ± 26 |
| RLPD | 3 | 0% ± 0 | 93% ± 13 | - | 0.43 ± 0.02 | 146 ± 47 |
| Online only | 3 | 0% ± 0 | 97% ± 6 | - | 0.46 ± 0.13 | 137 ± 9 |

* **Success before online:** right after offline training for Cal-QL and CQL, an untrained agent for the others.
* **Success at the end:** mean of the last three evaluations.
* **Lowest online:** worst evaluation during online training. A value far below the first column is the drop that Cal-QL is meant to prevent. Only for the two methods that train offline first.
* **Regret:** 1 minus the mean success rate over online training. Lower is better, 0 is perfect.
* **Steps per episode:** still separates methods once they all succeed. A failed episode counts as the time limit.
* Each evaluation is 20 episodes, so one success rate moves in steps of 5 points.

![Success rate](success.png)

![Diagnostics](diagnostics.png)
