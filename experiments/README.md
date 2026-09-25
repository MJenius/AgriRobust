# Experiments

Phase-specific scripts under `scripts/` train and evaluate the teacher/student models, distillation variants, corruption robustness, calibration/selective prediction, compression, and Android export. Each script has its own CLI entry point; there is no unified command interface.

Recorded metrics are written under `runs/P02_*` through `runs/P09_*`. These run directories are ignored by Git, as are training checkpoints under `checkpoints/`. The current working tree contains local result JSON files, but a clean checkout does not include them. Keep result JSON, configs, and run metadata together when archiving a new run.

## Reproduction requirements

- Python 3.11 and dependencies in `pyproject.toml` / `uv.lock`.
- The dataset files and manifests expected by each script.
- The matching trained checkpoints. Checkpoint paths are defined in configs and scripts; the checkpoints are not committed.
- Run commands from repository root. Set `PYTHONPATH=src` if the package is not installed editable.

The final comparison table can be rendered from the synthesis JSON without running experiments:

```powershell
$env:PYTHONPATH = "src"
python -m agrirobust.report
```

See the top-level README for the release scope, reported measurements, commands, and limitations. PlantDoc is a cross-dataset benchmark; no field-collected disease data are present.
