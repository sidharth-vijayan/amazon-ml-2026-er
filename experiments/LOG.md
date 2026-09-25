# Experiment and submission log

Every experiment that changes a number gets a row. Every leaderboard submission also gets a git tag
(`git tag sub-0925-1 && git push --tags`) and its two output files saved in Drive under submissions/.

| Date/time | Who | Tag / branch | Split | What changed | Val F0.5 | Blocking ceiling | LB score | Commit |
|---|---|---|---|---|---|---|---|---|
| 2026-09-25 17:59 | Sidharth | v0 | dev | v0 baseline, all stages (recipe o2o+ef) | 0.86957 | 0.8825 (pair recall 0.766, 18.7 cands/S1) | - | fbe62f2 |
| 2026-09-25 18:27 | Sidharth | sub-0925-1 (v0) | test | first submission: v0 model, recipe o2o+ef; test stages normalize 82s/4.5GB, blocking 551s/11.3GB (38.2M pairs), features 388s/11.8GB, predict 610s/11.9GB | 0.86957 (dev) | 0.8825 (dev) | 0.759 (23:51) | 72263fd |
