# LEGS-ISAC

Reference implementation of **LEGS-ISAC: Label-Efficient Geometric
Self-Supervised Localization for Integrated Sensing and Communication in
Cluttered Indoor Environments**.

The method localizes a target in a mmWave ISAC deployment without any
ground-truth coordinate, by labelling candidate positions with a geometric
consistency rule (two anchors with a direct-path explanation and a support ratio
above 0.35), training a small MLP ensemble on fourteen path-consistency
features, and refining the selected hypothesis with a path-aware Huber-weighted
least-squares step.

## Layout

```
run_all.py              experiment driver (stage selector)
legs_isac/channel.py    mmWave ISAC channel and layout simulator
legs_isac/geom.py       path-attribution geometry, candidate cloud, refinement
legs_isac/model.py      hypothesis scorer (MLP ensemble)
legs_isac/pipeline.py   dataset construction, pseudo-labels, inference, metrics
results/                the JSON files reported in the paper
```

## Install

```
pip install -r requirements.txt
```

CPU only, no GPU and no pretraining. Python 3.11 or newer.

## Reproduce

```
python run_all.py main        # Table 1, CDF figure, cdf.json / main.json
python run_all.py blockage    # blockage sweep
python run_all.py snr         # SNR sweep
python run_all.py fewshot     # label-budget sweep
python run_all.py fig         # layout and hypothesis-cloud figure
python run_all.py all         # every stage above
```

Each stage writes its metrics to `results/<stage>.json` and its figure to
`figures/<stage>.pdf`. The default operating point is 28 GHz, 400 MHz bandwidth,
10 dB reference SNR and a blockage probability of 0.25, with the office layout
(24 x 16 x 3.2 m, six anchors, two pillars).

## Reported numbers

| Method (office, n=196) | RMSE | Median | P90 | Acc@1 m |
|---|---|---|---|---|
| LS-ToA | 5.37 | 0.50 | 9.09 | 70.9 |
| RANSAC-ML | 6.55 | 0.50 | 12.29 | 64.8 |
| KNN fingerprint | 3.44 | 2.08 | 5.97 | 16.8 |
| MLP fingerprint | 1.72 | 1.08 | 2.43 | 45.4 |
| Ours, no self-supervision | 6.34 | 0.39 | 10.34 | 76.5 |
| **Ours, 0 label** | 2.39 | **0.30** | **0.71** | **93.4** |
| Ours, 10 labels | 2.85 | 0.30 | 0.74 | 92.3 |

## License

MIT. See `LICENSE`.
