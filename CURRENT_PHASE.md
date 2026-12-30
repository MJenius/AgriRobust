# Phase: Final Research Release — documentation and reproducibility alignment

## Objective

Release AgriRobust as a reproducible, evidence-linked study of reliability, robustness, uncertainty, compression, and deployment for on-device crop-disease classification under controlled benchmark shift.

## Status

The recorded project work covers dataset preparation, teacher and student training, response/feature/combined distillation, controlled corruption evaluation, validation-fitted calibration and abstention, dynamic quantization, TorchScript export, and Android deployment evaluation. Phase metrics and the final synthesis are stored locally under `experiments/runs/`; these outputs are ignored by Git and are not available in a clean clone. The release documentation is being aligned with the measurement records.

## Scope and evidence

- No field-collected plant-disease dataset is available; the project makes no field-validation claim.
- PlantVillage is used for controlled in-domain evaluation and deterministic corruptions.
- PlantDoc is a public cross-dataset crop benchmark, not a field-collected evaluation set.
- Six phone screen-recapture examples are qualitative only. One is a documented 99.7% high-confidence accepted error.
- Reported metrics are historical recorded results; see `experiments/runs/P09_final_synthesis/summary.json` and phase JSON files when present.

## Next Phase

Phase 10 investigates supervised target-domain head adaptation while preserving the
original zero-shot PlantDoc evaluation unchanged. It uses the original PlantDoc
object-detection train/test split, with photograph-grouped validation within the
training partition and quarantine of exact crop-hash or filename overlaps.
The original response-KD student remains the deployment baseline until the new
candidate is independently assessed for source-domain retention and mobile export.

## Main commands

From the repository root with Python 3.11 and the required datasets/checkpoints:

```powershell
$env:PYTHONPATH = "src"
python experiments/scripts/run_robustness_suite.py --device cpu --batch_size 128 --seed 42
python experiments/scripts/run_calibration_suite.py --device cpu --batch_size 128 --seed 42
python experiments/scripts/run_domain_adaptation.py --threads 4 --batch-size 64 --epochs 20
python -m agrirobust.report
uv run pytest -q
```

The report command regenerates a comparison table from the stored synthesis JSON; it does not rerun experiments. Full evaluation requires data and checkpoints absent from a clean checkout.
