#!/usr/bin/env python3
"""Collect metrics.json under artifacts/module2/ into CSV/JSON and optional sweep plots."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_runs(module2_root: Path) -> list[dict]:
    rows: list[dict] = []
    for metrics_path in sorted(module2_root.glob("**/metrics.json")):
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"skip {metrics_path}: {exc}", file=sys.stderr)
            continue
        cfg = payload.get("config") or {}
        met = payload.get("metrics") or {}
        rel = metrics_path.parent.relative_to(module2_root.parent)
        rows.append(
            {
                "run_id": str(metrics_path.parent.name),
                "subdir": str(rel),
                "position_encoding": cfg.get("position_encoding", ""),
                "learning_rate": cfg.get("learning_rate", ""),
                "context_length": cfg.get("context_length", ""),
                "d_model": cfg.get("d_model", ""),
                "n_layers": cfg.get("n_layers", ""),
                "epochs": cfg.get("epochs", ""),
                "steps_per_epoch": cfg.get("steps_per_epoch", ""),
                "best_val_loss": met.get("best_val_loss", ""),
                "best_validation_perplexity": met.get("best_validation_perplexity", ""),
                "best_validation_epoch": met.get("best_validation_epoch", ""),
                "runtime_seconds": payload.get("runtime_seconds", ""),
                "parameter_count": payload.get("parameter_count", ""),
                "device": payload.get("device", ""),
                "memory_footprint": json.dumps(payload.get("memory_footprint") or {}),
                "metrics_json": str(metrics_path),
            }
        )
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def plot_sweeps(rows: list[dict], out_path: Path) -> None:
    """Best-effort facet plots for tagged run_id prefixes."""
    if not rows:
        return

    def ppl(rid: str) -> float | None:
        for r in rows:
            if r["run_id"] == rid:
                v = r["best_validation_perplexity"]
                if v == "":
                    return None
                return float(v)
        return None

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    # LR sweep
    ax = axes[0, 0]
    for tag, label in [("screen_lr_1e-4", "1e-4"), ("screen_lr_3e-4", "3e-4"), ("screen_lr_1e-3", "1e-3")]:
        v = ppl(tag)
        if v is not None:
            ax.bar(label, v, color="steelblue", alpha=0.85)
    ax.set_ylabel("Best val perplexity")
    ax.set_title("Learning rate (screen)")
    ax.grid(axis="y", alpha=0.3)

    # Context sweep
    ax = axes[0, 1]
    for tag, label in [
        ("screen_ctx_32", "32"),
        ("screen_ctx_50", "50"),
        ("screen_ctx_80", "80"),
    ]:
        v = ppl(tag)
        if v is not None:
            ax.bar(label, v, color="seagreen", alpha=0.85)
    ax.set_title("Context length (screen, lr=3e-4)")
    ax.grid(axis="y", alpha=0.3)

    # Model size
    ax = axes[1, 0]
    for tag, label in [
        ("screen_size_d96_l2", "d96 L2"),
        ("screen_size_d128_l2", "d128 L2"),
        ("screen_size_d128_l3", "d128 L3"),
        ("screen_size_d160_l2", "d160 L2"),
    ]:
        v = ppl(tag)
        if v is not None:
            ax.bar(label, v, color="coral", alpha=0.85)
    ax.set_ylabel("Best val perplexity")
    ax.set_title("Model size (screen)")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)

    # PE comparison
    ax = axes[1, 1]
    for tag, label in [
        ("pe_sin", "sin"),
        ("pe_rope", "rope"),
        ("pe_none", "none"),
    ]:
        v = ppl(tag)
        if v is not None:
            ax.bar(label, v, color="purple", alpha=0.85)
    ax.set_title("Positional encoding (matched)")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("HM3 Module 2 screening summaries (lower perplexity is better)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def is_matrix_run(run_id: str) -> bool:
    return (
        run_id.startswith("screen_")
        or run_id.startswith("pe_")
        or run_id.startswith("confirm_")
        or run_id.startswith("attn_evo_")
    )


def main() -> None:
    project_root = Path(__file__).resolve().parent
    module2 = project_root / "artifacts" / "module2"
    out_dir = module2
    rows = load_runs(module2)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "module2_summary.csv"
    json_path = out_dir / "module2_summary.json"
    write_csv(rows, csv_path)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    matrix_rows = [r for r in rows if is_matrix_run(r["run_id"])]
    matrix_csv = out_dir / "module2_matrix_runs.csv"
    write_csv(matrix_rows, matrix_csv)
    plot_path = out_dir / "module2_sweep_facets.png"
    plot_sweeps(matrix_rows, plot_path)
    print(
        f"Wrote {csv_path} ({len(rows)} runs), {matrix_csv} ({len(matrix_rows)} matrix), "
        f"{json_path}, {plot_path}"
    )


if __name__ == "__main__":
    main()
