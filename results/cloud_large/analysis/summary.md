# PointMaze large, fixed goal

Mean ± standard deviation over seeds.

| Method | Seeds | Success before online | Success at the end | Lowest online | Regret | Steps per episode at the end |
|---|---|---|---|---|---|---|
| Cal-QL | 1 | 10% | 63% | 5% | 0.55 | 496 |
| CQL | 1 | 70% | 57% | 50% | 0.45 | 443 |
| RLPD | 1 | 0% | 88% | - | 0.50 | 246 |
| Online only | 1 | 0% | 3% | - | 0.95 | 775 |

* **Success before online:** right after offline training for Cal-QL and CQL, an untrained agent for the others.
* **Success at the end:** mean of the last three evaluations.
* **Lowest online:** worst evaluation during online training. A value far below the first column is the drop that Cal-QL is meant to prevent. Only for the two methods that train offline first.
* **Regret:** 1 minus the mean success rate over online training. Lower is better, 0 is perfect.
* **Steps per episode:** still separates methods once they all succeed. A failed episode counts as the time limit.
* Each evaluation is 20 episodes, so one success rate moves in steps of 5 points.

![Success rate](success.png)

![Diagnostics](diagnostics.png)
