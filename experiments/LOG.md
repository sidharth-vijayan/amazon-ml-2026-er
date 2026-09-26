# Experiment and submission log

Every experiment that changes a number gets a row. Every leaderboard submission also gets a git tag
(`git tag sub-0925-1 && git push --tags`) and its two output files saved in Drive under submissions/.

| Date/time | Who | Tag / branch | Split | What changed | Val F0.5 | Blocking ceiling | LB score | Commit |
|---|---|---|---|---|---|---|---|---|
| 2026-09-25 17:59 | Sidharth | v0 | dev | v0 baseline, all stages (recipe o2o+ef) | 0.86957 | 0.8825 (pair recall 0.766, 18.7 cands/S1) | - | fbe62f2 |
| 2026-09-25 18:27 | Sidharth | sub-0925-1 (v0) | test | first submission: v0 model, recipe o2o+ef; test stages normalize 82s/4.5GB, blocking 551s/11.3GB (38.2M pairs), features 388s/11.8GB, predict 610s/11.9GB | 0.86957 (dev) | 0.8825 (dev) | 0.759 (23:51) | 72263fd |
| 2026-09-26 00:08 | Sidharth | v1f | dev | features v1 (Harshvardhan), blocking v0 | 0.87172 | 0.8825 | - | 4c7c043 |
| 2026-09-26 00:20 | Sidharth | rehearsal | mid | features v1, blocking v0; 19 min, peak 9.9 GB (blocking 112s/6.5GB, features 484s/8.2GB, train 523s/9.9GB) | 0.83483 | 0.8501 (recall 0.708, 21.7 cands/S1) | - | 1b93d81 |
| 2026-09-26 00:58 | Sidharth | full_v1 | train (sample 0.4) | features v1, blocking v0; 37 min, peak 13.5 GB (norm 71s, blocking 633s/13.4GB 46.2M pairs, features 632s, train 702s) | 0.77015 (test mix 0.7623) | 0.7899 (recall 0.618, 20.9 cands/S1) | - | 1b93d81 |
| 2026-09-26 01:54 | Sidharth | full_v1 predict | test | test predict, recipe ef; 55 min (features 1218s/15.2GB, predict+decide 1695s), validator PASS; not yet submitted | 0.77015 | 0.7899 | - | 1b93d81 |
| 2026-09-26 10:23 | Sidharth | v2m | dev | features v2 + two-stage model (Harshvardhan), blocking v0 | 0.87559 (P 0.9973) | 0.8825 | - | c7a2d2d |
| 2026-09-26 13:15 | Sidharth | sub-0926-1 (full_v1) | test | full_v1 model (features v1, blocking v0), recipe ef | 0.77015 (full train) | 0.7899 | 0.771 (rank 1782) | 1b93d81 |
