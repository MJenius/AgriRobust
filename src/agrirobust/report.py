"""Render the public comparison table from the frozen Phase 9 JSON summary."""

import json
from pathlib import Path

from agrirobust.config import get_project_root


def render_summary() -> str:
    path = get_project_root() / "experiments/runs/P09_final_synthesis/summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    models = summary["empirical_summary"]
    rows = [
        ("Teacher", "teacher_convnext_tiny"),
        ("Student baseline", "student_baseline"),
        ("Response KD", "student_response_kd"),
        ("Dynamic INT8 export", "deployed_int8_champion"),
    ]
    output = [
        "| Model | Parameters | Size (MB) | PV accuracy | PV macro-F1 | PlantDoc accuracy | PlantDoc macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in rows:
        model = models[key]
        size = model.get("container_size_mb", model.get("size_mb"))
        output.append(
            f"| {label} | {model['parameters']:,} | {size:.2f} | "
            f"{model['clean_test_acc']:.2%} | {model['clean_test_macro_f1']:.4f} | "
            f"{model['plantdoc_cross_acc']:.2%} | {model['plantdoc_cross_macro_f1']:.4f} |"
        )
    return "\n".join(output) + "\n"


def main() -> None:
    print(render_summary(), end="")


if __name__ == "__main__":
    main()
