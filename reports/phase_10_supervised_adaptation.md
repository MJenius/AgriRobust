# Phase 10 - Supervised PlantDoc adaptation (exploratory)

Run: 2026-12-30, seed 42, local CPU, frozen response-distilled MobileNetV3-Small
backbone, 20 head-training epochs. Candidate selection uses grouped PlantDoc
validation only. This is a new supervised target-domain protocol, not the
historical zero-shot full-crop benchmark.

The manifest provides 8,431 training and 452 test crops. Eight exact crop hashes
appear in both official splits. The implementation quarantines entire
photograph groups when crop hashes or source filenames overlap the test, or
when a training crop lacks a verified hash. In total, 32 crops were excluded
for test overlap and 13 for missing identity; 6,833 train and 1,553 validation
crops remain. The untouched official test contains 452 crops.

| Held-out metric | Original | Selected target-only unweighted head |
|---|---:|---:|
| PlantDoc official test accuracy | 0.2500 | 0.5774 |
| PlantDoc official test macro-F1 | 0.1832 | 0.5716 |
| PlantVillage sampled test accuracy (760 images) | 0.9855 | 0.6066 |
| PlantVillage sampled test macro-F1 | 0.9854 | 0.5545 |

The original PlantDoc test partition was already included in the historical
zero-shot evaluation. Exact hash and filename checks do not rule out perceptual
near-duplicates. The candidate is not field-validated or exported to Android.
Although the target scores improved substantially, source-domain catastrophic
forgetting rules out promotion. The deployed checkpoint remains unchanged.

Reproduce the original exploratory run:

```powershell
python experiments/scripts/run_domain_adaptation.py --threads 4 --batch-size 64 --epochs 20
```

The generated `experiments/runs/P10_supervised_domain_adaptation/metrics_s42.json`
records the validation candidates, test outcomes, manifest and checkpoint hashes.
Candidate SHA-256: `14b5308379b9ff11ce4fb5c9da23daee0bef2fd1d01afc4afe6261011043ccdf`.

## Guarded source-retention experiment (seed 43)

The guarded run selects on grouped PlantDoc validation macro-F1 subject to a
maximum 0.05 absolute PlantVillage validation macro-F1 drop. It selected
`target_balanced_with_source_replay`; the source validation drop was 0.0039,
within the configured guard. The candidate uses supervised PlantDoc labels
and is not a zero-shot result.

| Metric | Original | Selected candidate |
|---|---:|---:|
| PlantDoc validation macro-F1 (selection data) | 0.1312 | 0.4722 |
| PlantVillage validation macro-F1 (retention guard) | 0.9842 | 0.9803 |
| PlantDoc official test accuracy (452 crops) | 0.2500 | 0.5708 |
| PlantDoc official test macro-F1 (452 crops) | 0.1832 | 0.5688 |
| PlantVillage sampled test accuracy (760 crops) | 0.9882 | 0.9829 |
| PlantVillage sampled test macro-F1 (760 crops) | 0.9880 | 0.9828 |

These are exploratory held-out outcomes, not an independent confirmatory
estimate: the official PlantDoc test partition was included in the historical
zero-shot evaluation, exact hash/filename checks do not exclude perceptual
near-duplicates, and the PlantVillage test is a stratified sample. No Android
export or field validation was performed. The deployment checkpoint was not
modified; the candidate and metrics are saved under
`experiments/runs/P10_supervised_domain_adaptation/source_guard_0.05/`.
The base-checkpoint SHA-256 recorded for this run is
`2b935203522c1a58ce94963b251ae80b9a6669a2c1f1c74658a48e36195eb8c6`.

Reproduce the seed-43 guarded run:

```powershell
python experiments/scripts/run_domain_adaptation.py --seed 43 --threads 4 --batch-size 64 --epochs 20 --max-source-val-f1-drop 0.05
```

The output records validation-based selection, source-retention metrics,
lineage hashes, and the candidate checksum. A new independently reserved
target holdout is required for a confirmatory claim after exploratory
iterations.
