# AgriRobust: Reliability, Robustness, and Uncertainty Evaluation for On-Device Crop Disease Classification

AgriRobust compares a compact crop-disease classifier with a larger teacher under clean benchmark data, controlled image corruptions, cross-dataset shift, post-hoc calibration, selective prediction, quantization, and mobile-runtime deployment. It is an evaluation study, not a field-validated diagnostic product. PlantVillage and PlantDoc are public benchmark datasets; the six screen-recapture examples are qualitative observations, not a representative field test set.

## Research questions

1. How much clean and cross-dataset performance does a MobileNetV3-Small student retain relative to a ConvNeXt-Tiny teacher?
2. How do response knowledge distillation and seven controlled corruption families affect performance?
3. Does validation-fitted temperature scaling improve confidence estimates, and when does confidence-based abstention fail?
4. Does the exported dynamic-INT8 TorchScript artifact preserve predictions and meet size and latency targets on the measured environments?

## Pipeline

```mermaid
flowchart LR
  A[PlantVillage train / validation] --> B[ConvNeXt-Tiny teacher]
  B -->|response distillation| C[MobileNetV3-Small student]
  A -->|supervised training| C
  D[PlantVillage held-out test] --> E[Clean and deterministic corruption evaluation]
  F[PlantDoc crop benchmark] --> G[Cross-dataset evaluation]
  C --> E
  C --> G
  H[Validation logits] --> I[Temperature scaling and threshold selection]
  I --> J[Held-out calibration and selective evaluation]
  C --> K[Dynamic INT8 / TorchScript export]
  K --> L[Host and Android deployment checks]
```

## Measured comparison

Values below are transcribed from [`summary.json`](experiments/runs/P09_final_synthesis/summary.json); they summarize recorded experiments and are not guarantees of a fresh rerun. The final row is the lineage **Response-KD MobileNetV3-Small → Dynamic INT8 TorchScript deployment**, not a separately trained model. Latency is environment-specific. The host CPU values are reported as stored; the Android phone number is a separate physical-device observation.

| Model | Parameters | Artifact size | PlantVillage test accuracy | PlantVillage macro-F1 | PlantDoc crop accuracy | PlantDoc crop macro-F1 | Host CPU latency | Phone latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny teacher | 27.85M | 106.31 MB | 98.31% | 0.9794 | 21.05% | 0.2062 | 75.29 ms | — |
| MobileNetV3-Small supervised | 1.56M | 6.08 MB | 99.75% | 0.9962 | 11.62% | 0.1298 | 18.41 ms | — |
| MobileNetV3-Small response-KD | 1.56M | 6.07 MB | 99.30% | 0.9884 | 18.39% | 0.1791 | 4.73 ms | — |
| Response-KD MobileNetV3-Small → Dynamic INT8 TorchScript deployment | 1.56M | 4.56 MB | 99.31% | 0.9887 | 18.41% | 0.1791 | 5.25 ms model / 9.18 ms end-to-end | 45.40 ms mean |

The student has 5.59% of the teacher's parameters. Response KD improved PlantDoc crop macro-F1 over the supervised student (0.1791 vs 0.1298) while reducing its recorded corruption mRCE from 100.00% to 79.87% (lower is better; normalized to the supervised student). Clean accuracy remains high on the controlled PlantVillage split, while all models show a large gap on PlantDoc. PlantDoc results are cross-dataset benchmark measurements, not evidence of agricultural field performance.

### Separate supervised target-domain adaptation

Phase 10 evaluates a frozen MobileNetV3-Small backbone with alternative classifier
heads trained using the original PlantDoc training partition. Photo-grouped
validation selects among the original head, target-only heads, and a head with
PlantVillage training replay. Exact crop-hash and filename overlaps are quarantined
before fitting; crops without a verified training hash are also quarantined.
The original PlantDoc test partition is scored only after selection.

These measurements are **not zero-shot generalization results** and must not be
compared directly with Phase 9's 8,883-crop evaluation. The source-domain test
sample estimates retention; it is not the full PlantVillage test. The candidate
does not replace the frozen Android deployment or its calibration constants.

Run locally with the existing datasets and response-KD checkpoint:

```powershell
python experiments/scripts/run_domain_adaptation.py --threads 4 --batch-size 64 --epochs 20
```

Outputs: `experiments/runs/P10_supervised_domain_adaptation/` (local/ignored).

The initial exploratory run (seed 42) improved accuracy from 25.00% to 57.74%
and macro-F1 from 0.1832 to 0.5716 on the same 452 official PlantDoc test crops,
but PlantVillage sampled-test macro-F1 fell from 0.9854 to 0.5545. That
unguarded candidate is not suitable for promotion. A subsequent guarded run
(seed 43, maximum source-validation macro-F1 drop 0.05) selected a candidate
whose source-validation macro-F1 drop was 0.0039; on the 452 PlantDoc test crops,
accuracy was 0.2500 to 0.5708 and macro-F1 was 0.1832 to 0.5688, while the
760-image PlantVillage sample macro-F1 was 0.9880 to 0.9828. These remain
exploratory outcomes: the PlantDoc test partition was used in the historical
zero-shot evaluation, exact hash/filename checks do not exclude perceptual
near-duplicates, and the PlantVillage result is sampled. The adapted candidate
is not promoted or deployed; the original checkpoint remains unchanged. An
independently reserved target holdout is required for a confirmatory claim.
See [Phase 10](reports/phase_10_supervised_adaptation.md).

## Robustness and uncertainty

The controlled corruption suite applies seven deterministic families (brightness, contrast, defocus blur, Gaussian noise, JPEG compression, resolution reduction, occlusion), each at five configured severities, to existing PlantVillage test images. The configuration and per-model measurements are stored in [`P05 metrics`](experiments/runs/P05_robustness_evaluation/metrics.json). These perturbations do not model all natural image shifts.

Temperature scaling was fit on validation data. In the recorded response-KD results, clean ECE changed from 0.0200 to 0.0020; on the PlantDoc benchmark ECE worsened from 0.3552 to 0.5632. The held-out benchmark thus shows calibration is distribution-dependent. The selected confidence threshold is 0.8143, but screen recapture of `03_plantdoc_potato_late_blight.jpg` produced an incorrect accepted prediction at 99.7% confidence. Temperature scaling and abstention are not safety guarantees. See [`P06 metrics`](experiments/runs/P06_calibration_abstention/metrics.json) and the [qualitative example log](data/examples/README.md).

## Deployment

The Response-KD MobileNetV3-Small was exported as a dynamic-INT8 TorchScript deployment artifact (4.56 MB); this is a compressed/exported version of the distilled student, not a separately trained model. It recorded 100% top-1 and top-5 agreement with the Python reference on the evaluated clean test set. Host measurements (model-only 5.25 ms; end-to-end 9.18 ms) use the host CPU and the benchmark procedure in [`mobile_benchmark.py`](src/agrirobust/deployment/mobile_benchmark.py). The recorded 45.40 ms mean is from a Samsung Galaxy A14 measurement documented by the project; device metadata and original test logs should be consulted before comparing it with another device. Peak RAM and CPU utilization are not reported. Dynamic quantization applies to the classifier linear layer; the convolutional backbone remains floating-point.

## Reproduction

Use Python 3.11 and install the locked project dependencies:

```powershell
uv sync --extra dev
```

Core evaluation commands (run from the repository root; dataset files and model checkpoints are required):

```powershell
$env:PYTHONPATH = "src"
python experiments/scripts/run_student_evaluation.py
python experiments/scripts/run_distillation_evaluation.py
python experiments/scripts/run_robustness_suite.py --device cpu --batch_size 128 --seed 42
python experiments/scripts/run_calibration_suite.py --device cpu --batch_size 128 --seed 42
python experiments/scripts/run_compression_suite.py
python experiments/scripts/run_android_validation.py
```

**The repository contains the evaluation and reporting pipeline, but the full benchmark cannot be reproduced from a clean checkout because the underlying datasets and training checkpoints are not distributed with the repository.**

| Level | What is available |
|---|---|
| Reproducible from repository | Tests, metric computation, report-generation code, synthesis rendering code, and evaluation code. Rendering the recorded synthesis still needs its JSON input. |
| Requires local artifacts | Benchmark numbers, checkpoint inference, and full corruption/calibration experiments require result JSON, datasets/manifests, and matching checkpoints. |
| Not established | Real-world field performance; no field-collected plant-disease dataset or field-performance evaluation is included. |

Training entry points are available in `experiments/scripts/train_teacher.py` and `experiments/scripts/run_distillation_suite.py`. Scripts expect local data/manifests and checkpoints described in their source/config; the raw datasets and training checkpoints are not distributed in this repository. Evaluation reruns therefore require obtaining the source datasets and training or otherwise supplying the matching checkpoints. The frozen phase metrics are local ignored run artifacts, so they are not included in a clean Git checkout.

Regenerate the release summary table from the synthesis JSON without retraining. The JSON is ignored by Git and must be supplied locally in a clean checkout:

```powershell
python -m agrirobust.report
```

Run fast verification tests:

```powershell
uv run pytest -q
```

## Repository map

```text
configs/                 project, dataset, and metric configuration
data/manifests/          split and dataset manifests (large files may be external)
data/examples/            qualitative screen-recapture examples and failure log
experiments/scripts/       training, evaluation, calibration, robustness, export scripts
experiments/runs/          local phase metrics and artifacts (ignored by Git)
src/agrirobust/            datasets, models, training, metrics, calibration, deployment
tests/                     unit and release regression tests
reports/                   phase reports and final synthesis
android/                   local Android inference application and model assets
```

## Limitations

- No field-collected plant-disease dataset is available; no field accuracy or field validation claim is made.
- PlantDoc is a cross-dataset crop benchmark with label/taxonomy limitations and a substantial distribution gap.
- Six phone screen-recapture cases are qualitative and too few for population-level conclusions; one is a 99.7% high-confidence false acceptance.
- Most reported model results use one principal checkpoint/seed; only explicitly listed multi-seed results have seed-level replication.
- Host latency and phone latency come from different hardware and procedures; do not compare them directly.
- Full retraining and benchmark reproduction require datasets/checkpoints absent from a clean checkout; the P09 synthesis JSON is also local/ignored.
- Calibration on in-domain validation data worsened ECE under PlantDoc shift. Confidence thresholding can fail under severe optical and domain shift.
- The current repository contains phase-specific scripts and frozen local metrics rather than a unified `python -m agrirobust` command surface. The report command only reformats existing summary results.

## Reports and citation

See [`reports/phase_09_final_synthesis.md`](reports/phase_09_final_synthesis.md), [`PROJECT_SOT.md`](PROJECT_SOT.md), and [`CURRENT_PHASE.md`](CURRENT_PHASE.md). No publication citation/DOI is assigned. For dataset citations and license terms, consult `configs/datasets.yaml` and the original dataset sources.
