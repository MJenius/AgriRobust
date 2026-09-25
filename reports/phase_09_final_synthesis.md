# AgriRobust: Reliability, Robustness, and Uncertainty Evaluation for On-Device Crop Disease Classification

## Abstract

This report consolidates recorded experiments comparing a ConvNeXt-Tiny teacher, a MobileNetV3-Small supervised student, a response-distilled student, and its dynamic-INT8 TorchScript export. Evaluation covers a held-out PlantVillage split, a PlantDoc crop benchmark, seven deterministic corruption families, validation-fitted temperature scaling, confidence-based abstention, and deployment measurements. The student uses 5.59% of teacher parameters. Response distillation improved PlantDoc crop macro-F1 from 0.1298 to 0.1791 and reduced normalized mean relative corruption error from 100.00% to 79.87%. In-domain temperature scaling reduced ECE from 0.0200 to 0.0020 but worsened PlantDoc ECE from 0.3552 to 0.5632. A screen-recapture example yielded a false accepted prediction at 99.7% confidence. These are benchmark and deployment observations; there is no field-collected disease dataset or field validation.

**Evidence source:** [`summary.json`](../experiments/runs/P09_final_synthesis/summary.json); phase metrics are in `experiments/runs/P02` through `P08` when available locally.

## Problem statement

The study asks how compression, distillation, controlled image corruption, calibration, abstention, and export affect crop-disease classification reliability. It distinguishes clean in-domain performance, controlled distribution shifts, cross-dataset benchmark performance, uncertainty behavior, and deployment performance. It does not establish real-world agricultural diagnostic performance.

## System overview

```mermaid
flowchart LR
  A[PlantVillage train and validation] --> B[ConvNeXt-Tiny teacher]
  B --> C[Response KD]
  A --> D[MobileNetV3-Small supervised baseline]
  C --> E[MobileNetV3-Small distilled student]
  F[Held-out PlantVillage test] --> G[Clean / corruption evaluation]
  H[PlantDoc crop benchmark] --> I[Cross-dataset evaluation]
  E --> G
  E --> I
  J[Validation logits] --> K[Temperature and threshold fitting]
  K --> L[Held-out uncertainty evaluation]
  E --> M[Dynamic INT8 classifier / TorchScript]
  M --> N[Python-reference parity and deployment timing]
```

## Teacher, student, and distillation

The teacher is ConvNeXt-Tiny (27,849,350 parameters). The deployment-oriented student is MobileNetV3-Small (1,556,806 parameters). Response KD uses temperature 4.0 and loss weight alpha 0.5 in the recorded configuration. The measured clean and PlantDoc metrics are summarized below. PlantDoc values refer to the benchmark crop set and should not be interpreted as field validation.

| Model | Parameters | Serialized size | PlantVillage accuracy | PlantVillage macro-F1 | PlantDoc crop accuracy | PlantDoc crop macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Teacher | 27.85M | 106.31 MB | 98.31% | 0.9794 | 21.05% | 0.2062 |
| Supervised student | 1.56M | 6.08 MB | 99.75% | 0.9962 | 11.62% | 0.1298 |
| Response-KD student | 1.56M | 6.07 MB | 99.30% | 0.9884 | 18.39% | 0.1791 |
| Response-KD MobileNetV3-Small → Dynamic INT8 TorchScript deployment | 1.56M | 4.56 MB | 99.31% | 0.9887 | 18.41% | 0.1791 |

The supervised student exceeded the teacher on the reported clean split, while the teacher performed best on PlantDoc. Response KD recovered some, but not all, of the student-to-teacher PlantDoc macro-F1 gap. No claim of statistical significance is made for these point comparisons.

## Knowledge distillation

The recorded ablations compare response, feature, and combined KD. Response KD had the strongest PlantDoc crop macro-F1 among the student variants listed in `P04` (0.1791); feature KD was 0.1349 and combined KD 0.1576. The primary research question is whether teacher outputs improve student behavior under benchmark shift without changing the student architecture. These are existing recorded runs, not a new rerun in this release pass.

## Robustness benchmark

Seven corruption families—brightness, contrast, defocus blur, Gaussian noise, JPEG compression, resolution reduction, and rectangular occlusion—were applied at five severities to PlantVillage test images. Per-condition metrics and frozen parameters are in [`P05 metrics`](../experiments/runs/P05_robustness_evaluation/metrics.json). Mean relative corruption error (mRCE) is normalized to the supervised student baseline, so lower is better: teacher 95.81%, supervised student 100.00%, response KD 79.87%. This normalized metric is not an absolute accuracy and should be read alongside each corruption curve in the phase metrics.

The recorded severity-5 results show the student’s remaining weaknesses: response KD accuracy was 11.28% under Gaussian noise and 24.36% under defocus blur, compared with 92.41% under contrast severity 5. The corruption family results are controlled perturbation evidence, not proof of natural robustness.

## Calibration and uncertainty

Temperature scaling was fit on validation logits and evaluated on held-out domains. The response-KD model’s recorded clean ECE changed from 0.0200 to 0.0020; clean accuracy remained 99.30%. On PlantDoc, ECE changed from 0.3552 to 0.5632 after applying the in-domain-fitted temperature. Thus, calibration transfer under distribution shift was poor in this benchmark. The phase artifact contains NLL, Brier score, reliability bins, confidence/error summaries, and error-detection measurements.

## Selective prediction

Confidence threshold selection used validation data; the frozen threshold is 0.8143. The held-out risk-coverage and operating-point results are available in [`P06 metrics`](../experiments/runs/P06_calibration_abstention/metrics.json). Confidence thresholding can reduce errors among accepted examples on familiar distributions, but the benchmark does not establish a universal acceptable risk level.

### Screen-recapture failure

In one of six qualitative phone screen-recapture cases, the digital input produced an abstained prediction at 55.9%, while photographing the displayed image produced the incorrect class `Corn — Gray leaf spot` at 99.7% confidence and accepted it. The six examples are not a representative sample and cannot estimate failure frequency. The case demonstrates that calibration and abstention did not prevent this severe optical/domain-shift failure. Full case notes are in [`data/examples/README.md`](../data/examples/README.md).

## Quantization and deployment

The Response-KD MobileNetV3-Small was exported for dynamic-INT8 TorchScript deployment; it is the compressed/exported distilled student, not a separately trained model. The export dynamically quantizes the classifier linear layer; the convolutional backbone remains floating point. The 4.56 MB container recorded 100% top-1/top-5 agreement with the Python reference on the evaluated clean test set. This parity is preserved as a regression condition in the test suite when the required assets are available.

| Measurement | Recorded value | Environment / scope |
|---|---:|---|
| Teacher host CPU mean | 75.29 ms | Batch-1 model timing; phase report |
| Supervised student host CPU mean | 18.41 ms | Batch-1 model timing; phase report |
| Response-KD student host CPU mean | 4.73 ms | Batch-1 model timing; phase report |
| INT8 TorchScript host mean | 5.25 ms model-only; 9.18 ms end-to-end | Host CPU; procedure in `mobile_benchmark.py` |
| Android phone mean | 45.40 ms | Samsung Galaxy A14; separate device run |

Host and phone timing numbers use different devices and procedures; they are not directly comparable. The recorded phase-8 host probe did not have an Android device connected. RAM and CPU utilization are not reported. Static convolutional INT8 quantization was unsupported by the recorded host backend; dynamic quantization was selected for the classifier.

## Experimental protocol and reproducibility

Configs live under `configs/`; code is under `src/agrirobust/`; phase-specific commands and outputs are under `experiments/`. Corruptions are deterministic for the recorded sample identity, severity, and seed. Temperature and abstention threshold were selected using validation data and applied to held-out test data. Checkpoints, raw datasets, and run outputs are not included in a clean checkout; run outputs are ignored by Git.

> **The repository contains the evaluation and reporting pipeline, but the full benchmark cannot be reproduced from a clean checkout because the underlying datasets and training checkpoints are not distributed with the repository.**

| Level | What is available |
|---|---|
| Reproducible from repository | Tests, metric computation, report-generation code, synthesis rendering code, and evaluation code. Rendering the recorded synthesis requires its JSON input. |
| Requires local artifacts | Benchmark numbers, checkpoint inference, and full corruption/calibration experiments require result JSON, datasets/manifests, and matching checkpoints. |
| Not established | Real-world field performance; there is no field-collected plant-disease dataset or field-performance evaluation. |

The JSON results available in this working tree support the reported summaries. The P09 synthesis JSON is itself ignored by Git, so a clean checkout also needs that file to render the stored comparison table.

To regenerate the comparison table without retraining, run from the repository root:

```powershell
$env:PYTHONPATH = "src"
python -m agrirobust.report
```

For evaluation reruns, see commands and prerequisites in [`README.md`](../README.md). Statistical intervals and paired hypothesis tests are not reported for the main four-model comparison. Only results with explicit multi-seed aggregation in their phase artifacts should be described as multi-seed results.

## Error analysis and limitations

The phase artifacts preserve per-class scores, confusion matrices, corruption-level results, and confidence-based failure summaries. The main risks are the large PlantVillage-to-PlantDoc performance gap, severe noise/blur degradation, poor calibration transfer, and the observed 99.7% false acceptance under screen recapture. The qualitative physical sample contains six examples only. There is no field-collected disease dataset, no population-level phone study, and no claim of field validation or production readiness. The report does not claim that synthetic corruptions cover natural environmental shifts.

## Conclusion

On these recorded benchmarks, MobileNetV3-Small provides a compact model, and response distillation improves the student’s PlantDoc crop score and normalized corruption result relative to its supervised baseline. The system remains vulnerable to cross-dataset shift and can be confidently wrong under optical screen recapture. Calibration and abstention should be treated as limited decision-support mechanisms, not safety guarantees. The project contribution is a reproducible, artifact-linked comparison of robustness, uncertainty, compression, and deployment behavior for a small crop-disease classifier under controlled benchmark shifts.
