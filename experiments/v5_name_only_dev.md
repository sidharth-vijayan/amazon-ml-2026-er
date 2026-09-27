# V5 name-only model experiments, dev fold 0

All variants used the same 5,121,384 dev candidate pairs from main's v5 blocker with its default top-25 cap and **without a local stage-0 pruner**. Fold 0 contains 44,034 S1 entities. Thus the before/after comparisons are controlled, but their absolute scores do not represent the full_v5 candidate distribution. The official `ber.evaluate.report` metric and each run's best `o2o+ef` recipe were used.

| Variant | F0.5 | India | US | Micro P | Micro R | Scored empty-address true-pair recall |
|---|---:|---:|---:|---:|---:|---:|
| Baseline `h_v5_base` | 0.982732 | 0.975716 | 0.987447 | 0.997177 | 0.955310 | 3590/4116 = 0.872206 |
| Name frequency `h_v5_namefreq` | 0.982749 | 0.975452 | 0.987652 | 0.997244 | 0.954942 | 3592/4116 = 0.872692 |
| Sibling confidence `h_v5_sibling` | 0.982950 | 0.975778 | 0.987769 | 0.997326 | 0.955120 | 3580/4116 = 0.869776 |
| Both signals `h_v5_combined` | 0.982937 | 0.975875 | 0.987681 | 0.997380 | 0.954778 | 3559/4116 = 0.864674 |

Across all 6,744 true pairs with an empty address on either side, only 4,116 reached the model. The baseline selected 3,590, so its total recall on this cohort is 0.532325. With both addresses present, 142,814 true pairs reached the model and 141,919 were selected (scored-pair recall 0.993733).

The name-count features have a negligible dev gain and add feature-generation work. Sibling confidence improves overall F0.5 but **does not recover the targeted empty-address misses**. Combining the signals made empty-address recall worse and did not beat sibling confidence alone. Both experiments are opt-in: `BER_FEATURE_NAME_FREQUENCY=1` when building features, and `BER_CTX_SIBLING_CONFIDENCE=1` when training. Predict infers sibling context from the saved model. Training wall times for the first two runs span a machine sleep and are not valid performance measurements. The sibling-only model trained in 789 seconds, peak 4.62 GB. The full test suite passed (27 tests).
