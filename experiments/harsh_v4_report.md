# Decision and model v4 dev results (27 September)

The decision experiment tuned on even `s1_rid` in the 66,305-S1 error pack and held odd IDs untouched. `apply_v2` scales probabilities by 0.98, runs expected F0.5 selection, then resolves S2/S3 ownership. It is a small gain and lowers recall slightly; integration is optional.

| Pack half | Recipe | Macro F0.5 | India | US | Micro P | Micro R |
|---|---|---:|---:|---:|---:|---:|
| Even (tune) | o2o+ef | 0.954779 | 0.929698 | 0.971349 | 0.990223 | 0.894484 |
| Even (tune) | v2 | 0.955011 | 0.930007 | 0.971529 | 0.990506 | 0.894398 |
| Odd (holdout) | o2o+ef | 0.954774 | 0.928070 | 0.972626 | 0.989358 | 0.895048 |
| Odd (holdout) | v2 | 0.954816 | 0.927893 | 0.972813 | 0.989413 | 0.894829 |

Dev v4 used 5,121,384 pairs and 44,034 validation S1s. Variants changed one component at a time; all used `o2o+ef` for this comparison.

| Variant | F0.5 | India | US | Micro P | Micro R | Training stage |
|---|---:|---:|---:|---:|---:|---:|
| `h_v4` baseline | 0.982732 | 0.975716 | 0.987447 | 0.997177 | 0.955310 | 863 s |
| `h_v4_lr01` | 0.982905 | 0.975619 | 0.987800 | 0.997224 | 0.955205 | unavailable: host slept |
| `h_v4_name` | 0.982922 | 0.975769 | 0.987729 | 0.997244 | 0.955093 | 1,180 s, concurrent |
| `h_v4_addr` | 0.982832 | 0.975649 | 0.987659 | 0.997116 | 0.955605 | 1,295 s, concurrent |

Choose `h_v4_lr01` for the full run: its 0.1 stage-1 learning rate uses fewer trees and the standard feature set. Cached-feature prediction on 5.12M dev pairs took 199 s, peak 4.18 GB; linear projection to 13M pairs is 8.4 min. Baseline feature generation took 210 s on dev, projecting to 8.9 min; combined estimate is 17.3 min, subject to full-data effects. The name model had slightly better F0.5 but its extra feature generation may exceed the total 20-minute limit. Its cached-feature prediction took 265 s, peak 4.45 GB, projecting to 11.2 min for 13M pairs.

Set `BER_STAGE1_LEARNING_RATE=0.1` before training `h_v4_lr01`. `BER_FEATURE_NAME_RARITY=1` and `BER_FEATURE_ADDR_CONTEXT=1` enable the separate feature experiments. Use the same feature flag when generating test features for a chosen model. All tests passed: 28/28.
