LEGS-ISAC: Label-Efficient Geometric Self-Supervised Localization for Integrated Sensing and Communication in Cluttered Indoor Environments.

Layout:
run_all.py            experiment driver (stage selector, single-seed exploratory runs)
rev2.py               ten-seed protocol: main table, blockage, SNR, cross-layout, ablation, few-shot, calibration, speed
rev3.py               same protocol, revision-3 refits (used by rev4)
rev4.py               revision-4 experiments: information-symmetric max-support baseline,
                      true-NLL calibration fit, two-level (seed-cluster) bootstrap, extended baseline set
legs_isac/channel.py  mmWave ISAC channel and layout simulator
legs_isac/geom.py     path-attribution geometry, candidate cloud, refinement
legs_isac/model.py    hypothesis scorer (MLP ensemble)
legs_isac/pipeline.py dataset construction, pseudo-labels, inference, metrics
results/              JSON files of the single-seed driver (run_all.py)
results_v4/           JSON files reported in the paper (ten seeds)

Install: pip install -r requirements.txt
CPU only, no GPU and no pretraining. Python 3.11 or newer.

Reproduce the paper tables:
python rev2.py main:10 sweep:10 cross:10 abl:10 few:10 calib:10 speed
python rev4.py base:10 ext:10 calib:10 calib:10:bp5:0.05 calib:10:bp45:0.45 auc

`rev4.py base` writes results_v4/base_v4.json (five geometric methods, ten seeds) and
`rev4.py ext` writes results_v4/base_v4_ext.json (the four learned / convex baselines,
same ten seeds). `calib[:nseed]` writes the calibration fits; `auc` writes the prior AUCs.

Reported numbers (office layout, ten seeds, pooled n = 2008, 10 dB SNR, p_b = 0.25):
| Method | RMSE (m) | MAE | Median | P90 | Acc@1 m (%) |
|---|---|---|---|---|---|
| LS-ToA | 5.60 | 2.57 | 0.43 | 10.44 | 72.5 |
| RANSAC-ML | 7.70 | 4.08 | 0.46 | 14.48 | 64.7 |
| AllPath-WLS (attribution off) | 9.14 | 6.70 | 5.63 | 15.10 | 27.4 |
| MaxSupport-Geo* (plain max-support start, attribution off) | 11.97 | 8.79 | 7.27 | 21.53 | 27.1 |
| MaxSupport-Geo-dagger (plain start + attributed refinement) | 13.59 | 10.10 | 9.35 | 23.58 | 30.5 |
| MaxSupport-Geo (attributed start + two path-aware sweeps) | 2.44 | 0.83 | 0.32 | 0.99 | 90.1 |
| KNN fingerprint | 3.53 | 2.72 | 2.03 | 5.76 | 17.7 |
| MLP fingerprint | 1.60 | 1.27 | 1.07 | 2.29 | 46.3 |
| LEGS-ISAC (no labels) | 1.07 | 0.44 | 0.27 | 0.64 | 96.5 |

Per-seed mean +- std over the ten seeds: LEGS-ISAC 1.03 +- 0.32 m RMSE and 96.5 +- 1.6 % accuracy;
MaxSupport-Geo 2.38 +- 0.60 m and 90.1 +- 2.0 %. Paired differences use a two-level bootstrap
(seeds resampled first, then samples within each seed; 4000 replicates, so the smallest attainable
p value is 2.5e-4).

License: MIT. See LICENSE.
