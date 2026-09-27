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
| 2026-09-26 11:34 | Sidharth | blocking v2 (Shubham), name TF-IDF off | mid | blocking only: 4184s, peak 9.7 GB; too slow for full data (India address search > 80 min on full train, stopped) | - | 0.9841 (recall 0.955, 25.3 cands/S1) | - | 372576a |
| 2026-09-26 13:15 | Sidharth | Harshvardhan address keys | mid | blocking only: 574s, peak 14.8 GB | - | 0.9454 (recall 0.883, 22.2 cands/S1) | - | 9dc5fc3 |
| 2026-09-26 14:21 | Sidharth | blocking v3 | mid | keys + compact + address anchors + pruned address TF-IDF (max_df 0.01), S1 chunked: 763s, peak 7.2 GB | - | 0.9476 (recall 0.888; India 0.774, US 0.963) | - | 4bfb34a |
| 2026-09-26 14:36 | Sidharth | blocking v3 + cross-script ranking | mid | cross-script pairs ranked by address: 753s, peak 7.2 GB | - | 0.9781 (recall 0.936; India 0.895, US 0.963; 22.7 cands/S1) | - | 7bd8935 |
| 2026-09-26 14:40 | Sidharth | stage-0 pruner (Harshvardhan) k=10 m=3 | mid | on v3 candidates: 22.7 -> 7.0 cands/S1, recall loss 0.0008; 313s, 6.6 GB | - | - | - | aed532f |
| 2026-09-26 16:55 | Sidharth | normalize v1 (Shankhadeep, b02a095) | dev | blocking v3 on dev: v0 norm recall 0.9515 (India 0.918, US 0.974) vs v1 norm 0.9481 (India 0.913, US 0.972); v1 dev normalize 28s, 0.6 GB; not merged | - | - | - | b02a095 |
| 2026-09-26 18:15 | Sidharth | full_v2 | train (sample 0.6) | blocking v3 + stage-0 pruner k10 m3 (50.4M -> 15.9M pairs) + features v2 + two-stage model; blocking+prune 7604s, features 823s; total 3h28m, peak 12.8 GB | 0.95689 | 0.9709 (recall 0.918, 7.2 cands/S1, p95 10) | - | 0724f8c |
| 2026-09-26 19:25 | Sidharth | full_v2 predict | test | test run 69 min, peak 14.2 GB: blocking+prune 2948s (40.5M -> 13.4M pairs, 7.7/S1), features 554s, predict+decide 526s; recipe o2o+ef, 5.39M matches; validator PASS (--check-ids); candidate_pairs.tsv 194 MB (v0: 514 MB); submitted 23:30 as sub-0926-2 | 0.95689 (test mix 0.9507) | 0.9709 | 0.941167 | 0724f8c |
| 2026-09-27 00:58 | Sidharth | full_v3 | train (sample 1.0) | full_v2 config retrained on 100% of S1 entities (cached v3+pruner candidates); features 1172s, total 1h51m, peak 12.4 GB | 0.95908 (ef) | 0.9710 | - | 660f4c6 |
| 2026-09-27 01:20 | Sidharth | blocking v4 (default caps) | mid | phonetic passes + rarest-word anchors + French words: 1099s, 8.6 GB; recall before prune 0.9517 (India 0.924, US 0.970), pruner k10/m3 0.9512 at 7.5/S1 | - | 0.9842 | - | 49c35ab |
| 2026-09-27 01:45 | Sidharth | blocking v4 loose (cap 40, TF-IDF top-5) | mid | 1011s, 9.3 GB; before prune 0.9591 (India 0.935, US 0.975); pruner k10/m3 0.9579 at 7.5/S1 | - | 0.9866 | - | 6e1cd8a |
| 2026-09-27 02:25 | Sidharth | blocking v5 (cap 100 + inline pruner) | mid | 1034s, 9.5 GB; before prune 0.9719 (India 0.956, US 0.982); pruner k10/m3 0.9679 at 7.4/S1; ~98% of v4 misses were cut by the per-S1 cap | - | 0.9907 | - | b8c53ba |
| 2026-09-27 08:29 | Sidharth | full_v5 | train (sample 1.0) | v4 normalize + blocking v5 (cap 100, inline pruner keep 15, then k10/m3: 32.5M -> 17.4M pairs) + phonetic features + two-stage model; blocking 11334s (peak 15.3 GB), features 1563s, train 8430s; total 6h00m, peak 15.5 GB; India 0.9650, US 0.9804, test-mix 0.9719; P 0.9954 R 0.9368 | 0.97424 (ef) | 0.9845 (recall 0.954, 7.9 cands/S1, p95 10) | - | b8c53ba |
| 2026-09-27 10:52 | Sidharth | full_v5 predict | test | blocking 6811s (peak 17.5 GB, 14.65M pairs, 8.5/S1), features 846s, predict+decide 644s (stage 1 capped at 500 trees); 5.71M matches; validator PASS | - | - | - | b8c53ba |
| 2026-09-27 11:18 | Sidharth | full_v5_all predict | test | same features, all stage-1 trees (BER_STAGE1_ITERATIONS=0): 1532s, peak 12.2 GB; 5.70M matches; validator PASS (--check-ids). Tree-cap check on full_v3 fold 0 via predict(): 500 trees 0.9513 vs all 0.9540 | - | - | - | b8c53ba |
| 2026-09-27 13:17 | Sidharth | runA | train (sample 1.0) | full_v5 config with stage-1 learning rate 0.08 (BER_STAGE1_LR) on cached v5 candidates+features; train 6030s, peak 14.6 GB; India 0.9652, US 0.9805, test-mix 0.9720; P 0.9955 R 0.9367 | 0.97437 (ef) | 0.9845 (recall 0.954, 7.9 cands/S1) | - | 70452a9 |
| 2026-09-27 13:50 | Sidharth | probe: full_v5_all with France emptied | test | LB probe for France's share: 0.961103 -> 0.830. With 15.0% France S1s and ~5.5% true singletons, France F0.5 is about 0.93 (0.92-0.94) and India+US about 0.966 (validation test-mix 0.972) | - | - | 0.830 | 70452a9 |
