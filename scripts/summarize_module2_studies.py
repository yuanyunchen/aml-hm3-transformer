#!/usr/bin/env python3
"""Aggregate HM3 Module 2 screening and confirmatory metrics into CSV/JSON and comparison plots.

Reads existing metrics.json files only; does not train models.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HM3_ROOT = Path(__file__).resolve().parents[1]
STUDIES = HM3_ROOT / "artifacts" / "studies"
OUT_DIR = STUDIES
PLOT_DIR = STUDIES / "plots"


def load_metrics(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def screening_rows() -> list[dict]:
    screen = STUDIES / "screen"
    rows = []
    for sub in sorted(screen.iterdir()):
        if not sub.is_dir():
            continue
        mpath = sub / "metrics.json"
        if not mpath.exists():
            continue
        m = load_metrics(mpath)
        cfg = m["config"]
        mem = m.get("memory_footprint") or {}
        rows.append(
            {
                "phase": "screening",
                "run_id": sub.name,
                "position_encoding": cfg.get("position_encoding"),
                "learning_rate": cfg.get("learning_rate"),
                "context_length": cfg.get("context_length"),
                "d_model": cfg.get("d_model"),
                "n_layers": cfg.get("n_layers"),
                "epochs": cfg.get("epochs"),
                "steps_per_epoch": cfg.get("steps_per_epoch"),
                "best_validation_perplexity": m["metrics"]["best_validation_perplexity"],
                "best_val_loss": m["metrics"]["best_val_loss"],
                "best_validation_epoch": m["metrics"]["best_validation_epoch"],
                "runtime_seconds": m.get("runtime_seconds"),
                "parameter_count": m.get("parameter_count"),
                "ru_maxrss_bytes": mem.get("ru_maxrss"),
                "metrics_json": str(mpath),
            }
        )
    return rows


def confirm_rows() -> list[dict]:
    confirm = STUDIES / "confirm"
    rows = []
    for sub in sorted(confirm.iterdir()):
        if not sub.is_dir():
            continue
        mpath = sub / "metrics.json"
        if not mpath.exists():
            continue
        m = load_metrics(mpath)
        cfg = m["config"]
        mem = m.get("memory_footprint") or {}
        art = m.get("artifacts") or {}
        rows.append(
            {
                "phase": "confirmatory",
                "run_id": sub.name,
                "position_encoding": cfg.get("position_encoding"),
                "learning_rate": cfg.get("learning_rate"),
                "context_length": cfg.get("context_length"),
                "d_model": cfg.get("d_model"),
                "n_layers": cfg.get("n_layers"),
                "epochs": cfg.get("epochs"),
                "steps_per_epoch": cfg.get("steps_per_epoch"),
                "best_validation_perplexity": m["metrics"]["best_validation_perplexity"],
                "best_val_loss": m["metrics"]["best_val_loss"],
                "best_validation_epoch": m["metrics"]["best_validation_epoch"],
                "attention_snapshot_epochs": m["metrics"].get("attention_snapshot_epochs"),
                "runtime_seconds": m.get("runtime_seconds"),
                "parameter_count": m.get("parameter_count"),
                "ru_maxrss_bytes": mem.get("ru_maxrss"),
                "attention_evolution_png": art.get("attention_evolution_mean_heads"),
                "attention_heatmap_png": art.get("attention_heatmap"),
                "metrics_json": str(mpath),
            }
        )
    return rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            flat = {k: r.get(k, "") for k in fieldnames}
            for k, v in list(flat.items()):
                if isinstance(v, list):
                    flat[k] = json.dumps(v)
            w.writerow(flat)


def plot_screening_bars(rows: list[dict]) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: r["best_validation_perplexity"])
    labels = [r["run_id"] for r in ordered]
    ppls = [r["best_validation_perplexity"] for r in ordered]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(labels, ppls, color="#2c5282")
    ax.set_xlabel("Best validation perplexity (lower is better)")
    ax.set_title("Screening runs: validation perplexity (Tiny Shakespeare)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "screening_perplexity_ranked.png", dpi=200)
    plt.close(fig)


def plot_pe_screening(pe_rows: list[dict]) -> None:
    """pe_rope, pe_none vs base sinusoidal at matched lr=3e-4 in screening."""
    order = ["base", "pe_rope", "pe_none"]
    by_id = {r["run_id"]: r for r in pe_rows}
    labels = []
    ppls = []
    for rid in order:
        if rid in by_id:
            labels.append(rid)
            ppls.append(by_id[rid]["best_validation_perplexity"])
    fig, ax = plt.subplots(figsize=(6, 4))
    x = range(len(labels))
    ax.bar(x, ppls, color=["#4a5568", "#2b6cb0", "#718096"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Best val perplexity")
    ax.set_title("Positional encoding (screening, lr=3e-4, 8 epochs)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "screening_positional_encoding_lr0p0003.png", dpi=200)
    plt.close(fig)


def plot_confirmatory_pe(rows: list[dict]) -> None:
    order = ["sin_lr1e3", "rope_lr1e3", "none_lr1e3"]
    by_id = {r["run_id"]: r for r in rows}
    labels = ["sin", "rope", "none"]
    ppls = [by_id[k]["best_validation_perplexity"] for k in order]
    runtimes = [by_id[k]["runtime_seconds"] for k in order]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    x = [0, 1, 2]
    w = 0.35
    b1 = ax1.bar([i - w / 2 for i in x], ppls, width=w, label="Val perplexity", color="#2c5282")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Best validation perplexity")
    ax1.set_title("Confirmatory PE comparison (lr=1e-3, matched schedule)")
    ax2 = ax1.twinx()
    b2 = ax2.bar([i + w / 2 for i in x], runtimes, width=w, label="Wall time (s)", color="#c05621", alpha=0.85)
    ax2.set_ylabel("Runtime (seconds)")
    ax1.legend(handles=[b1, b2], loc="upper center", ncols=2, frameon=False)
    ax1.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "confirmatory_pe_ppl_and_runtime.png", dpi=200)
    plt.close(fig)


def rewrite_confirmatory_attention_tokens() -> None:
    confirm_dir = STUDIES / "confirm"
    header = "Attention tokens used for confirmatory attention visualizations."
    for sub in sorted(confirm_dir.iterdir()):
        if not sub.is_dir():
            continue
        token_path = sub / "attention_tokens.txt"
        if not token_path.exists():
            continue
        raw_text = token_path.read_text(encoding="utf-8")
        if raw_text.startswith(header):
            continue
        tokens = raw_text.splitlines()
        preview = "".join(token.replace("·", " ").replace("\\n", "\n") for token in tokens)
        lines = [
            header,
            'Literal "\\n" denotes newline characters inside a token; "·" marks a tokenizer space prefix.',
            "",
            "Index | Token",
        ]
        for idx, token in enumerate(tokens):
            lines.append(f"{idx:02d} | {json.dumps(token, ensure_ascii=False)}")
        lines.extend(["", "Decoded preview:", preview, ""])
        token_path.write_text("\n".join(lines), encoding="utf-8")


def plot_val_loss_confirmatory() -> None:
    """Overlay validation loss curves for the three confirmatory runs."""
    runs = ["sin_lr1e3", "rope_lr1e3", "none_lr1e3"]
    colors = {"sin_lr1e3": "#2c5282", "rope_lr1e3": "#2f855a", "none_lr1e3": "#c05621"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for rid in runs:
        csv_path = STUDIES / "confirm" / rid / "training_history.csv"
        epochs = []
        vals = []
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                epochs.append(int(row["epoch"]))
                vals.append(float(row["val_loss"]))
        ax.plot(epochs, vals, marker="o", label=rid.replace("_lr1e3", ""), color=colors[rid])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation loss")
    ax.set_title("Attention-training context: validation loss vs epoch (confirmatory runs)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "confirmatory_val_loss_overlay.png", dpi=200)
    plt.close(fig)


def plot_runtime_vs_ppl(all_rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in all_rows:
        phase = r["phase"]
        color = "#2c5282" if phase == "screening" else "#c05621"
        marker = "o" if phase == "screening" else "s"
        ax.scatter(
            r["runtime_seconds"],
            r["best_validation_perplexity"],
            c=color,
            marker=marker,
            s=60,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.5,
        )
        ax.annotate(
            r["run_id"],
            (r["runtime_seconds"], r["best_validation_perplexity"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
        )
    ax.set_xlabel("Runtime (seconds)")
    ax.set_ylabel("Best validation perplexity")
    ax.set_title("Runtime vs perplexity (circles=screening, squares=confirmatory)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "runtime_vs_perplexity_all_runs.png", dpi=200)
    plt.close(fig)


def main() -> None:
    srows = screening_rows()
    crows = confirm_rows()
    all_rows = srows + crows

    fieldnames = [
        "phase",
        "run_id",
        "position_encoding",
        "learning_rate",
        "context_length",
        "d_model",
        "n_layers",
        "epochs",
        "steps_per_epoch",
        "best_validation_perplexity",
        "best_val_loss",
        "best_validation_epoch",
        "runtime_seconds",
        "parameter_count",
        "ru_maxrss_bytes",
        "attention_snapshot_epochs",
        "attention_evolution_png",
        "attention_heatmap_png",
        "metrics_json",
    ]

    write_csv(OUT_DIR / "screening_summary.csv", fieldnames, srows)
    write_csv(OUT_DIR / "confirmatory_summary.csv", fieldnames, crows)
    write_csv(OUT_DIR / "all_runs_summary.csv", fieldnames, all_rows)

    master = {
        "generated_from": "metrics.json under artifacts/studies/screen and confirm",
        "screening": srows,
        "confirmatory": crows,
        "best_overall": min(all_rows, key=lambda r: r["best_validation_perplexity"]),
        "discussion_pointers": {
            "attention_patterns": "Per-run attention_heatmap.png and attention_tokens.txt under each run directory.",
            "attention_evolution": "Confirmatory runs include attention_evolution_mean_heads.png and metrics.attention_snapshot_epochs.",
            "hyperparameter_stability": "Screening shows lr sensitivity (lr_1e4 vs lr_1e3 vs base); context and width tradeoffs in ctx_* and model_* runs.",
            "positional_encodings": "Screening PE at lr=3e-4: base vs pe_rope vs pe_none. Confirmatory at lr=1e-3: sin vs rope vs none with matched epochs/steps.",
            "runtime_memory": "runtime_seconds and memory_footprint.ru_maxrss in each metrics.json; larger ctx_80 and model_large increase wall time.",
        },
    }
    with open(OUT_DIR / "module2_master_summary.json", "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    plot_screening_bars(srows)
    pe_subset = [r for r in srows if r["run_id"] in ("base", "pe_rope", "pe_none")]
    plot_pe_screening(pe_subset)
    plot_confirmatory_pe(crows)
    rewrite_confirmatory_attention_tokens()
    plot_val_loss_confirmatory()
    plot_runtime_vs_ppl(all_rows)

    print("Wrote:", OUT_DIR / "screening_summary.csv")
    print("Wrote:", OUT_DIR / "confirmatory_summary.csv")
    print("Wrote:", OUT_DIR / "all_runs_summary.csv")
    print("Wrote:", OUT_DIR / "module2_master_summary.json")
    print("Plots:", PLOT_DIR)


if __name__ == "__main__":
    main()
