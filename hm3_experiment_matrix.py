#!/usr/bin/env python3
"""Run multi-round HM3 hyperparameter sweeps and aggregate metrics into tables and plots."""

from __future__ import annotations

import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent
SOLVER = PROJECT_ROOT / "solve_hm3_transformer.py"
OUT_DIR = PROJECT_ROOT / "artifacts" / "module2"


def run_experiment(name: str, extra_args: Sequence[str]) -> None:
    cmd = [sys.executable, str(SOLVER), "--artifact-subdir", f"module2/{name}", *extra_args]
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


def load_metrics_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def val_loss_stability(history_csv: Path, last_n: int = 4) -> float | None:
    if not history_csv.exists():
        return None
    rows: List[Dict[str, str]] = []
    with history_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
    if len(rows) < 2:
        return None
    tail = rows[-last_n:] if len(rows) >= last_n else rows
    vals = [float(r["val_loss"]) for r in tail]
    if len(vals) < 2:
        return None
    return float(statistics.pstdev(vals))


def append_aggregate_row(
    writer: csv.DictWriter,
    round_id: str,
    name: str,
    metrics_path: Path,
    notes: str = "",
) -> None:
    payload = load_metrics_json(metrics_path)
    cfg = payload["config"]
    met = payload["metrics"]
    hist = Path(payload["artifacts"]["history_csv"])
    stab = val_loss_stability(hist)
    mem = payload.get("memory_footprint", {})
    row = {
        "round": round_id,
        "run_name": name,
        "position_encoding": cfg.get("position_encoding", ""),
        "learning_rate": cfg.get("learning_rate", ""),
        "context_length": cfg.get("context_length", ""),
        "d_model": cfg.get("d_model", ""),
        "n_heads": cfg.get("n_heads", ""),
        "n_layers": cfg.get("n_layers", ""),
        "epochs": cfg.get("epochs", ""),
        "steps_per_epoch": cfg.get("steps_per_epoch", ""),
        "best_val_loss": met.get("best_val_loss", ""),
        "best_val_ppl": met.get("best_validation_perplexity", ""),
        "best_epoch": met.get("best_validation_epoch", ""),
        "runtime_seconds": payload.get("runtime_seconds", ""),
        "parameter_count": payload.get("parameter_count", ""),
        "val_loss_stdev_last_epochs": stab if stab is not None else "",
        "peak_cuda_bytes": mem.get("peak_cuda_bytes", ""),
        "current_mps_bytes": mem.get("current_mps_bytes", ""),
        "ru_maxrss": mem.get("ru_maxrss", ""),
        "metrics_json": str(metrics_path),
        "notes": notes,
    }
    writer.writerow(row)


def plot_bar_group(
    out_path: Path,
    title: str,
    labels: Sequence[str],
    ppls: Sequence[float],
    ylabel: str = "Best validation perplexity",
) -> None:
    plt.figure(figsize=(max(6.0, len(labels) * 1.1), 4.2))
    x = range(len(labels))
    plt.bar(x, ppls, color="steelblue")
    plt.xticks(list(x), labels, rotation=25, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_from_aggregate(csv_path: Path, plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, str]] = []
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)

    def subset(prefix: str) -> List[Dict[str, str]]:
        return [r for r in rows if r["run_name"].startswith(prefix)]

    def ppl_series(sub: List[Dict[str, str]]) -> tuple[List[str], List[float]]:
        labels: List[str] = []
        ppls: List[float] = []
        for r in sorted(sub, key=lambda x: x["run_name"]):
            if r["best_val_ppl"] == "":
                continue
            labels.append(r["run_name"].split("_", 2)[-1] if "_" in r["run_name"] else r["run_name"])
            ppls.append(float(r["best_val_ppl"]))
        return labels, ppls

    for prefix, title, fname in [
        ("R1_lr_", "Round 1: learning-rate sweep (sinusoidal PE, ctx=50, d=128)", "sweep_learning_rate.png"),
        ("R2_ctx_", "Round 2: context-length sweep (lr=3e-4, sin PE, d=128)", "sweep_context_length.png"),
        ("R3_size_", "Round 3: model-size sweep (lr=3e-4, sin PE, ctx=50)", "sweep_model_size.png"),
        ("R4_pe_", "Round 4: positional encoding (matched schedule)", "sweep_position_encoding.png"),
    ]:
        sub = subset(prefix)
        if len(sub) < 2:
            continue
        labels, ppls = ppl_series(sub)
        if not ppls:
            continue
        plot_bar_group(plots_dir / fname, title, labels, ppls)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aggregate_csv = OUT_DIR / "experiment_matrix.csv"
    fieldnames = [
        "round",
        "run_name",
        "position_encoding",
        "learning_rate",
        "context_length",
        "d_model",
        "n_heads",
        "n_layers",
        "epochs",
        "steps_per_epoch",
        "best_val_loss",
        "best_val_ppl",
        "best_epoch",
        "runtime_seconds",
        "parameter_count",
        "val_loss_stdev_last_epochs",
        "peak_cuda_bytes",
        "current_mps_bytes",
        "ru_maxrss",
        "metrics_json",
        "notes",
    ]

    # Screening-style schedule for sweeps (rounds 1-3): slightly shorter but comparable.
    screen = ["--epochs", "14", "--steps-per-epoch", "52", "--eval-batches", "12"]
    # Matched comparison for positional encodings (round 4): a bit longer.
    pe_round = ["--epochs", "18", "--steps-per-epoch", "58", "--eval-batches", "14"]
    # Attention evolution run
    evo_epochs = ["--epochs", "18", "--steps-per-epoch", "58", "--eval-batches", "14"]

    experiments: List[tuple[str, str, List[str]]] = []

    # Round 1: learning-rate sweep
    for lr, tag in [
        ("5e-5", "5e-5"),
        ("1e-4", "1e-4"),
        ("2e-4", "2e-4"),
        ("3e-4", "3e-4"),
        ("6e-4", "6e-4"),
        ("1e-3", "1e-3"),
    ]:
        experiments.append(
            (
                "R1",
                f"R1_lr_{tag}",
                screen
                + [
                    "--position-encoding",
                    "sinusoidal",
                    "--context-length",
                    "50",
                    "--learning-rate",
                    lr,
                ],
            )
        )

    # Round 2: context length (anchor lr at mid-range sweep winner candidate 3e-4)
    for ctx, tag in [("32", "32"), ("40", "40"), ("50", "50"), ("64", "64"), ("80", "80")]:
        experiments.append(
            (
                "R2",
                f"R2_ctx_{tag}",
                screen
                + [
                    "--position-encoding",
                    "sinusoidal",
                    "--learning-rate",
                    "3e-4",
                    "--context-length",
                    ctx,
                ],
            )
        )

    # Round 3: model size
    for spec, tag in [
        (["--d-model", "64", "--n-heads", "4", "--n-layers", "2"], "dm64_nl2"),
        (["--d-model", "96", "--n-heads", "4", "--n-layers", "2"], "dm96_nl2"),
        (["--d-model", "128", "--n-heads", "4", "--n-layers", "2"], "dm128_nl2"),
        (["--d-model", "128", "--n-heads", "4", "--n-layers", "3"], "dm128_nl3"),
    ]:
        experiments.append(
            (
                "R3",
                f"R3_size_{tag}",
                screen + ["--position-encoding", "sinusoidal", "--learning-rate", "3e-4", "--context-length", "50"]
                + spec,
            )
        )

    # Round 4: positional encodings (matched)
    for pe, tag in [
        ("sinusoidal", "sin"),
        ("rope", "rope"),
        ("none", "none"),
    ]:
        experiments.append(
            (
                "R4",
                f"R4_pe_{tag}",
                pe_round
                + [
                    "--position-encoding",
                    pe,
                    "--learning-rate",
                    "3e-4",
                    "--context-length",
                    "50",
                    "--d-model",
                    "128",
                    "--n-heads",
                    "4",
                    "--n-layers",
                    "2",
                ],
            )
        )

    # Round 5: attention evolution on fixed validation prefix (sinusoidal baseline settings)
    experiments.append(
        (
            "R5",
            "R5_attention_evo",
            evo_epochs
            + [
                "--position-encoding",
                "sinusoidal",
                "--learning-rate",
                "3e-4",
                "--context-length",
                "50",
                "--attention-snapshot-epochs",
                "1,3,5,7,9,11,13,15,17,18",
            ],
        )
    )

    with aggregate_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for round_id, name, args in experiments:
            run_experiment(name, args)
            metrics_path = OUT_DIR / name / "metrics.json"
            append_aggregate_row(writer, round_id, name, metrics_path)

    plot_from_aggregate(aggregate_csv, OUT_DIR / "plots")

    # Best run by validation perplexity
    rows: List[Dict[str, str]] = []
    with aggregate_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
    best = min(
        (r for r in rows if r["best_val_ppl"] not in ("", None)),
        key=lambda r: float(r["best_val_ppl"]),
        default=None,
    )
    best_path = OUT_DIR / "best_run.json"
    if best:
        best_path.write_text(json.dumps(best, indent=2), encoding="utf-8")

    r4_rows = [r for r in rows if r["run_name"].startswith("R4_pe_")]
    best_r4 = None
    if r4_rows:
        best_r4 = min(r4_rows, key=lambda r: float(r["best_val_ppl"]))
        (OUT_DIR / "best_run_round4_positional_matched.json").write_text(
            json.dumps(best_r4, indent=2),
            encoding="utf-8",
        )

    summary_payload = {
        "aggregate_csv": str(aggregate_csv),
        "best_val_ppl_globally_in_matrix": best,
        "best_val_ppl_matched_positional_round_r4": best_r4,
        "notes": (
            "Global minimum PPL may come from a shorter screening schedule (R1). "
            "Round R4 uses a longer matched schedule for fair sinusoidal vs RoPE vs none comparison."
        ),
    }
    (OUT_DIR / "experiment_matrix_summary.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )

    print(f"\nWrote {aggregate_csv}")
    print(f"Plots under {OUT_DIR / 'plots'}")
    if best:
        print(
            f"Best run by val PPL (entire matrix): {best['run_name']} "
            f"PPL={float(best['best_val_ppl']):.2f}"
        )
    if best_r4:
        print(
            f"Best matched positional round (R4): {best_r4['run_name']} "
            f"PPL={float(best_r4['best_val_ppl']):.2f}"
        )


if __name__ == "__main__":
    main()
