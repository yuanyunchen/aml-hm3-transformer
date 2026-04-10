#!/usr/bin/env python3
"""Train a tiny Transformer on Tiny Shakespeare for AML HM3."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import resource
import sys
import time
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


@dataclass
class TrainingConfig:
    seed: int = 42
    vocab_size: int = 320
    context_length: int = 50
    batch_size: int = 64
    epochs: int = 24
    steps_per_epoch: int = 80
    eval_batches: int = 20
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    ff_multiplier: int = 4
    dropout: float = 0.1
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    min_pair_count: int = 2
    max_attention_tokens: int = 24
    generation_tokens: int = 200
    position_encoding: str = "sinusoidal"
    rope_theta: float = 10000.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def apply_safe_backends(device: torch.device) -> None:
    """Enable safe math kernels where supported (no precision tricks that change semantics)."""
    if device.type == "cuda" and hasattr(torch.backends.cuda, "matmul"):
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
        except Exception:
            pass
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def download_text(target_path: Path) -> str:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if not target_path.exists():
        urllib.request.urlretrieve(DATA_URL, target_path)
    return target_path.read_text(encoding="utf-8")


class BytePairTokenizer:
    """A lightweight byte-level BPE tokenizer with deterministic merges."""

    def __init__(self, vocab_size: int, min_pair_count: int = 2) -> None:
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 for byte-level BPE")
        self.vocab_size = vocab_size
        self.min_pair_count = min_pair_count
        self.id_to_bytes: Dict[int, bytes] = {idx: bytes([idx]) for idx in range(256)}
        self.merges: List[Tuple[Tuple[int, int], int]] = []

    @staticmethod
    def _replace_pair(tokens: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
        merged: List[int] = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
                merged.append(new_id)
                i += 2
            else:
                merged.append(tokens[i])
                i += 1
        return merged

    def fit(self, text: str) -> List[int]:
        tokens = list(text.encode("utf-8"))
        while len(self.id_to_bytes) < self.vocab_size:
            pair_counts = Counter(zip(tokens, tokens[1:]))
            if not pair_counts:
                break
            best_pair, freq = pair_counts.most_common(1)[0]
            if freq < self.min_pair_count:
                break
            new_id = len(self.id_to_bytes)
            self.id_to_bytes[new_id] = self.id_to_bytes[best_pair[0]] + self.id_to_bytes[best_pair[1]]
            self.merges.append((best_pair, new_id))
            tokens = self._replace_pair(tokens, best_pair, new_id)
        return tokens

    def encode(self, text: str) -> List[int]:
        tokens = list(text.encode("utf-8"))
        for pair, new_id in self.merges:
            tokens = self._replace_pair(tokens, pair, new_id)
        return tokens

    def decode(self, token_ids: Sequence[int]) -> str:
        payload = b"".join(self.id_to_bytes[token_id] for token_id in token_ids)
        return payload.decode("utf-8", errors="replace")

    def token_label(self, token_id: int, max_width: int = 8) -> str:
        text = self.id_to_bytes[token_id].decode("utf-8", errors="replace")
        text = text.replace("\n", "\\n").replace("\t", "\\t").replace(" ", "·")
        if len(text) > max_width:
            text = text[: max_width - 1] + "..."
        return text or "<EMPTY>"

    def save(self, path: Path) -> None:
        payload = {
            "vocab_size": len(self.id_to_bytes),
            "min_pair_count": self.min_pair_count,
            "merges": [
                {"pair": [int(pair[0]), int(pair[1])], "new_id": int(new_id)}
                for pair, new_id in self.merges
            ],
            "id_to_bytes": {str(idx): list(value) for idx, value in self.id_to_bytes.items()},
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x / rms) * self.weight


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class IdentityPositionalEncoding(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    return torch.cat([-x2, x1], dim=-1)


class RotaryEmbedding(nn.Module):
    """RoPE frequencies for one attention head (head_dim must be even)."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires even head_dim (d_model divisible by n_heads)")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(dtype=dtype)
        sin = emb.sin().to(dtype=dtype)
        return cos, sin


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        context_length: int,
        use_rope: bool = False,
        rope: RotaryEmbedding | None = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.rope = rope
        if use_rope and rope is None:
            raise ValueError("RoPE attention requires a RotaryEmbedding module")
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(context_length, context_length, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.unsqueeze(0).unsqueeze(0), persistent=False)

    def _apply_rope(self, q: torch.Tensor, k: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.rope is not None
        cos, sin = self.rope(seq_len, q.device, q.dtype)
        cos = cos.view(1, 1, seq_len, self.head_dim)
        sin = sin.view(1, 1, seq_len, self.head_dim)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        return q, k

    def _attention_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_len: int,
        return_attention: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        batch_size = q.shape[0]
        if not return_attention:
            dropout_p = float(self.attn_dropout.p) if self.training else 0.0
            try:
                context = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=None,
                    dropout_p=dropout_p,
                    is_causal=True,
                )
                context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
                output = self.resid_dropout(self.out_proj(context))
                return output, None
            except Exception:
                pass

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~self.causal_mask[:, :, :seq_len, :seq_len], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        dropped = self.attn_dropout(weights)
        context = dropped @ v
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        output = self.resid_dropout(self.out_proj(context))
        return output, weights if return_attention else None

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q, k = self._apply_rope(q, k, seq_len)

        return self._attention_forward(q, k, v, seq_len, return_attention)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, ff_multiplier: int, dropout: float) -> None:
        super().__init__()
        hidden = d_model * ff_multiplier
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ff_multiplier: int,
        dropout: float,
        context_length: int,
        use_rope: bool = False,
        rope: RotaryEmbedding | None = None,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.ffn_norm = RMSNorm(d_model)
        self.attn = MultiHeadSelfAttention(
            d_model, n_heads, dropout, context_length, use_rope=use_rope, rope=rope
        )
        self.ffn = FeedForward(d_model, ff_multiplier, dropout)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, attention = self.attn(self.attn_norm(x), return_attention=return_attention)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, attention


class TinyTransformerLM(nn.Module):
    def __init__(self, config: TrainingConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        head_dim = config.d_model // config.n_heads
        if config.position_encoding == "sinusoidal":
            self.position = SinusoidalPositionalEncoding(config.d_model, config.context_length)
            self.rope_module: RotaryEmbedding | None = None
            self.use_rope_in_attn = False
        elif config.position_encoding == "none":
            self.position = IdentityPositionalEncoding()
            self.rope_module = None
            self.use_rope_in_attn = False
        elif config.position_encoding == "rope":
            self.position = IdentityPositionalEncoding()
            self.rope_module = RotaryEmbedding(
                head_dim=head_dim,
                max_seq_len=config.context_length,
                theta=config.rope_theta,
            )
            self.use_rope_in_attn = True
        else:
            raise ValueError(
                f"Unsupported positional encoding: {config.position_encoding} "
                "(expected sinusoidal, rope, or none)"
            )
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    ff_multiplier=config.ff_multiplier,
                    dropout=config.dropout,
                    context_length=config.context_length,
                    use_rope=self.use_rope_in_attn,
                    rope=self.rope_module,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_attentions: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor | None, List[torch.Tensor] | None]:
        x = self.token_embedding(idx)
        x = self.dropout(self.position(x))

        attentions: List[torch.Tensor] = []
        for block in self.blocks:
            x, attention = block(x, return_attention=return_attentions)
            if return_attentions and attention is not None:
                attentions.append(attention.detach())

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, attentions if return_attentions else None

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.context_length :]
            logits, _, _ = self(idx_cond)
            next_token_logits = logits[:, -1, :]
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


def sample_batch(data: torch.Tensor, config: TrainingConfig, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - config.context_length - 1
    starts = torch.randint(0, max_start + 1, (config.batch_size,))
    x = torch.stack([data[start : start + config.context_length] for start in starts])
    y = torch.stack([data[start + 1 : start + config.context_length + 1] for start in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: TinyTransformerLM,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    config: TrainingConfig,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    metrics: Dict[str, float] = {}
    for split_name, data in {"train": train_tokens, "val": val_tokens}.items():
        losses = []
        for _ in range(config.eval_batches):
            xb, yb = sample_batch(data, config, device)
            _, loss, _ = model(xb, yb)
            losses.append(float(loss.item()))
        metrics[split_name] = sum(losses) / len(losses)
    return metrics


def plot_loss_curves(
    history: List[Dict[str, float]],
    output_path: Path,
    title_suffix: str = "",
) -> None:
    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["val_loss"] for row in history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train loss", marker="o")
    plt.plot(epochs, val_losses, label="Validation loss", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    title = "Tiny Transformer training on Tiny Shakespeare"
    if title_suffix:
        title = f"{title}\n{title_suffix}"
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _config_schedule_match(
    current_config: Dict[str, object],
    baseline_config: Dict[str, object],
) -> bool:
    """True if training schedule hyperparameters match (excluding positional encoding choice)."""
    defaults = asdict(TrainingConfig())
    schedule_keys = [
        "seed",
        "vocab_size",
        "context_length",
        "batch_size",
        "epochs",
        "steps_per_epoch",
        "eval_batches",
        "d_model",
        "n_heads",
        "n_layers",
        "ff_multiplier",
        "dropout",
        "learning_rate",
        "weight_decay",
        "min_pair_count",
        "max_attention_tokens",
        "generation_tokens",
        "rope_theta",
    ]
    for key in schedule_keys:
        cur = current_config.get(key, defaults.get(key))
        base = baseline_config.get(key, defaults.get(key))
        if cur != base:
            return False
    return True


@torch.no_grad()
def capture_last_block_attention(
    model: TinyTransformerLM,
    val_tokens: torch.Tensor,
    config: TrainingConfig,
    device: torch.device,
) -> torch.Tensor:
    """Return attention weights from the last block: shape (n_heads, L, L)."""
    attention_tokens = val_tokens[: config.max_attention_tokens].tolist()
    attention_input = torch.tensor([attention_tokens], dtype=torch.long, device=device)
    _, _, attentions = model(attention_input, return_attentions=True)
    if attentions is None:
        raise RuntimeError("Attention collection failed during snapshot")
    return attentions[-1][0].detach()


def plot_attention_evolution_row(
    snapshots: List[Tuple[int, torch.Tensor]],
    labels: Sequence[str],
    output_path: Path,
    title: str = "Mean attention (last block) evolution",
) -> None:
    if not snapshots:
        return
    n = len(snapshots)
    fig, axes = plt.subplots(1, n, figsize=(min(4.2 * n, 22), 4.2))
    if n == 1:
        axes = [axes]
    global_max = 0.0
    matrices: List[np.ndarray] = []
    for _, attn in snapshots:
        m = attn.mean(dim=0).cpu().numpy()
        matrices.append(m)
        global_max = max(global_max, float(m.max()))
    vmax = max(global_max, 1e-6)
    for ax, epoch, matrix in zip(axes, [e for e, _ in snapshots], matrices):
        im = ax.imshow(matrix, cmap="magma", vmin=0.0, vmax=vmax)
        ax.set_title(f"Epoch {epoch}")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def collect_memory_footprint(device: torch.device) -> Dict[str, float | int | str]:
    """Best-effort peak or current memory use; ru_maxrss units differ by OS."""
    stats: Dict[str, float | int | str] = {}
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            stats["peak_cuda_bytes"] = int(torch.cuda.max_memory_allocated(device))
        except Exception:
            pass
    if device.type == "mps" and hasattr(torch, "mps"):
        try:
            stats["current_mps_bytes"] = int(torch.mps.current_allocated_memory())
        except Exception:
            pass
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats["ru_maxrss"] = int(usage)
    stats["ru_maxrss_note"] = "darwin: bytes; linux: kilobytes (see getrusage(2))"
    stats["platform"] = sys.platform
    return stats


def plot_attention_heatmap(attention: torch.Tensor, labels: Sequence[str], output_path: Path) -> None:
    mean_attention = attention.mean(dim=0).cpu().numpy()
    head_zero = attention[0].cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for axis, matrix, title in [
        (axes[0], head_zero, "Head 0 attention"),
        (axes[1], mean_attention, "Mean attention across heads"),
    ]:
        image = axis.imshow(matrix, cmap="magma", vmin=0.0, vmax=float(matrix.max()))
        axis.set_title(title)
        axis.set_xticks(range(len(labels)))
        axis.set_yticks(range(len(labels)))
        axis.set_xticklabels(labels, rotation=90, fontsize=8)
        axis.set_yticklabels(labels, fontsize=8)
        axis.set_xlabel("Key tokens")
        axis.set_ylabel("Query tokens")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def save_history_csv(history: Iterable[Dict[str, float]], path: Path) -> None:
    rows = list(history)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss", "epoch_seconds"])
        writer.writeheader()
        writer.writerows(rows)


def write_summary(
    path: Path,
    config: TrainingConfig,
    metrics: Dict[str, float | int | str],
    runtime_seconds: float,
    parameter_count: int,
    sample_text: str,
    artifact_dir: Path,
) -> None:
    lines = [
        "AML HM3 experiment summary",
        "Student: Yunchen Yuan (yy3610)",
        "",
        "Configuration",
        f"- seed: {config.seed}",
        f"- vocab_size: {config.vocab_size}",
        f"- context_length: {config.context_length}",
        f"- d_model: {config.d_model}",
        f"- n_heads: {config.n_heads}",
        f"- n_layers: {config.n_layers}",
        f"- ff_multiplier: {config.ff_multiplier}",
        f"- dropout: {config.dropout}",
        f"- epochs: {config.epochs}",
        f"- steps_per_epoch: {config.steps_per_epoch}",
        f"- batch_size: {config.batch_size}",
        f"- eval_batches: {config.eval_batches}",
        f"- learning_rate: {config.learning_rate}",
        f"- weight_decay: {config.weight_decay}",
        f"- min_pair_count: {config.min_pair_count}",
        f"- position_encoding: {config.position_encoding}",
        f"- rope_theta: {config.rope_theta}",
        "",
        "Results",
        f"- best_validation_epoch: {metrics['best_validation_epoch']}",
        f"- best_validation_loss: {metrics['best_val_loss']:.4f}",
        f"- best_validation_perplexity: {metrics['best_validation_perplexity']:.4f}",
        f"- best_epoch_training_loss: {metrics['best_epoch_train_loss']:.4f}",
        f"- last_epoch_training_loss: {metrics['last_epoch_train_loss']:.4f}",
        f"- last_epoch_validation_loss: {metrics['last_epoch_val_loss']:.4f}",
        f"- parameter_count: {parameter_count}",
        f"- runtime_seconds: {runtime_seconds:.2f}",
        f"- metric_definition: {metrics['metric_definition']}",
        "",
        "Artifacts",
        f"- loss_curves: {artifact_dir / 'loss_curves.png'}",
        f"- attention_heatmap: {artifact_dir / 'attention_heatmap.png'}",
        f"- attention_tokens: {artifact_dir / 'attention_tokens.txt'}",
        f"- metrics: {artifact_dir / 'metrics.json'}",
        f"- history: {artifact_dir / 'training_history.csv'}",
        f"- sample_generation: {artifact_dir / 'sample_generation.txt'}",
        f"- model_checkpoint: {artifact_dir / 'best_model.pt'}",
        f"- tokenizer: {artifact_dir / 'tokenizer.json'}",
        "",
        "Sample generation",
        sample_text.strip(),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_comparison_artifacts(
    baseline_metrics_path: Path,
    current_metrics_payload: Dict[str, object],
    artifact_root: Path,
    output_stem: str,
) -> Tuple[Path, Path]:
    baseline_payload = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
    baseline_metrics = baseline_payload["metrics"]
    baseline_config = baseline_payload["config"]
    current_metrics = current_metrics_payload["metrics"]
    current_config = current_metrics_payload["config"]

    loss_delta = current_metrics["best_val_loss"] - baseline_metrics["best_val_loss"]
    ppl_delta = current_metrics["best_validation_perplexity"] - baseline_metrics["best_validation_perplexity"]
    ppl_delta_pct = (ppl_delta / baseline_metrics["best_validation_perplexity"]) * 100.0
    matched_schedule = _config_schedule_match(current_config, baseline_config)

    baseline_pe = str(baseline_config.get("position_encoding", "sinusoidal"))
    current_pe = str(current_config.get("position_encoding", "sinusoidal"))
    if ppl_delta > 0:
        takeaway = (
            f"Compared to baseline ({baseline_pe}), the run using {current_pe} positional encoding "
            f"has higher best validation perplexity by {ppl_delta:.2f} ({ppl_delta_pct:.1f}% relative "
            "to baseline perplexity)."
        )
    elif ppl_delta < 0:
        takeaway = (
            f"Compared to baseline ({baseline_pe}), the run using {current_pe} positional encoding "
            f"has lower best validation perplexity by {-ppl_delta:.2f} ({-ppl_delta_pct:.1f}% relative "
            "to baseline perplexity)."
        )
    else:
        takeaway = (
            f"Compared to baseline ({baseline_pe}), best validation perplexity is unchanged "
            f"for {current_pe} positional encoding under this setup."
        )

    comparison_payload = {
        "experiment": "positional_encoding_ablation",
        "baseline_metrics_path": str(baseline_metrics_path),
        "ablation_metrics_path": str(current_metrics_payload["artifacts"]["metrics_file"]),
        "matched_training_schedule": matched_schedule,
        "baseline": {
            "position_encoding": baseline_config.get("position_encoding", "sinusoidal"),
            "best_validation_epoch": baseline_metrics["best_validation_epoch"],
            "best_val_loss": baseline_metrics["best_val_loss"],
            "best_validation_perplexity": baseline_metrics["best_validation_perplexity"],
            "runtime_seconds": baseline_payload["runtime_seconds"],
        },
        "ablation": {
            "position_encoding": current_config["position_encoding"],
            "best_validation_epoch": current_metrics["best_validation_epoch"],
            "best_val_loss": current_metrics["best_val_loss"],
            "best_validation_perplexity": current_metrics["best_validation_perplexity"],
            "runtime_seconds": current_metrics_payload["runtime_seconds"],
        },
        "delta": {
            "best_val_loss": loss_delta,
            "best_validation_perplexity": ppl_delta,
            "best_validation_perplexity_pct": ppl_delta_pct,
        },
        "takeaway": takeaway,
    }

    json_path = artifact_root / f"{output_stem}.json"
    txt_path = artifact_root / f"{output_stem}.txt"
    json_path.write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")
    txt_path.write_text(
        "\n".join(
            [
                "Targeted discussion experiment: positional encoding ablation",
                f"Baseline metrics: {baseline_metrics_path}",
                f"Ablation metrics: {current_metrics_payload['artifacts']['metrics_file']}",
                f"Matched training schedule: {matched_schedule}",
                "",
                f"Baseline ({baseline_pe} positional encoding)",
                f"- best_validation_loss: {baseline_metrics['best_val_loss']:.4f}",
                f"- best_validation_perplexity: {baseline_metrics['best_validation_perplexity']:.4f}",
                f"- runtime_seconds: {baseline_payload['runtime_seconds']:.2f}",
                "",
                f"Ablation ({current_config['position_encoding']} positional encoding)",
                f"- best_validation_loss: {current_metrics['best_val_loss']:.4f}",
                f"- best_validation_perplexity: {current_metrics['best_validation_perplexity']:.4f}",
                f"- runtime_seconds: {current_metrics_payload['runtime_seconds']:.2f}",
                "",
                "Difference (ablation - baseline)",
                f"- best_validation_loss: {loss_delta:+.4f}",
                f"- best_validation_perplexity: {ppl_delta:+.4f} ({ppl_delta_pct:+.1f}%)",
                "",
                f"Takeaway: {takeaway}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return json_path, txt_path


def train_model(
    config: TrainingConfig,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    device: torch.device,
    artifact_dir: Path | None = None,
    tokenizer: BytePairTokenizer | None = None,
    snapshot_epochs: List[int] | None = None,
) -> Tuple[TinyTransformerLM, List[Dict[str, float]], Dict[str, float | int | str], float]:
    model = TinyTransformerLM(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    best_state: Dict[str, torch.Tensor] | None = None
    start_time = time.time()
    attention_snapshots: List[Tuple[int, torch.Tensor]] = []
    snapshot_set = set(snapshot_epochs or [])
    capture_attention = (
        artifact_dir is not None
        and tokenizer is not None
        and snapshot_set
    )

    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_start = time.time()
        for _ in range(config.steps_per_epoch):
            xb, yb = sample_batch(train_tokens, config, device)
            _, loss, _ = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        metrics = estimate_loss(model, train_tokens, val_tokens, config, device)
        epoch_seconds = time.time() - epoch_start
        history.append(
            {
                "epoch": epoch,
                "train_loss": metrics["train"],
                "val_loss": metrics["val"],
                "epoch_seconds": epoch_seconds,
            }
        )
        print(
            f"Epoch {epoch}/{config.epochs} | "
            f"train_loss={metrics['train']:.4f} | "
            f"val_loss={metrics['val']:.4f} | "
            f"time={epoch_seconds:.1f}s"
        )
        if capture_attention and epoch in snapshot_set:
            assert artifact_dir is not None and tokenizer is not None
            attn_tensor = capture_last_block_attention(model, val_tokens, config, device)
            attention_snapshots.append((epoch, attn_tensor.cpu()))
            labels = [
                tokenizer.token_label(int(tid))
                for tid in val_tokens[: config.max_attention_tokens].tolist()
            ]
            plot_attention_heatmap(
                attn_tensor,
                labels,
                artifact_dir / f"attention_snapshot_epoch_{epoch:03d}.png",
            )
        if metrics["val"] < best_val_loss:
            best_val_loss = metrics["val"]
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)

    best_epoch_metrics = min(history, key=lambda row: row["val_loss"])
    last_epoch_metrics = history[-1]
    runtime_seconds = time.time() - start_time
    summary_metrics = {
        "best_validation_epoch": int(best_epoch_metrics["epoch"]),
        "best_val_loss": best_val_loss,
        "best_epoch_train_loss": best_epoch_metrics["train_loss"],
        "best_validation_perplexity": math.exp(best_val_loss),
        "last_epoch_train_loss": last_epoch_metrics["train_loss"],
        "last_epoch_val_loss": last_epoch_metrics["val_loss"],
        "metric_definition": (
            "best_* values come from the epoch in training_history.csv with the lowest "
            "validation loss; last_epoch_* values come from the final CSV row."
        ),
        "attention_snapshot_epochs": [int(e) for e, _ in attention_snapshots],
    }
    if capture_attention and attention_snapshots and artifact_dir is not None and tokenizer is not None:
        labels = [
            tokenizer.token_label(int(tid))
            for tid in val_tokens[: config.max_attention_tokens].tolist()
        ]
        plot_attention_evolution_row(
            attention_snapshots,
            labels,
            artifact_dir / "attention_evolution_mean_heads.png",
            title=(
                f"Attention evolution (PE={config.position_encoding}, "
                f"ctx={config.context_length}, d={config.d_model})"
            ),
        )
    return model, history, summary_metrics, runtime_seconds


@torch.no_grad()
def build_artifacts(
    model: TinyTransformerLM,
    tokenizer: BytePairTokenizer,
    val_tokens: torch.Tensor,
    config: TrainingConfig,
    device: torch.device,
    artifact_dir: Path,
) -> str:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    sample_ids = val_tokens[: config.context_length + 1].tolist()
    prompt = torch.tensor([sample_ids[:12]], dtype=torch.long, device=device)
    generated = model.generate(prompt, max_new_tokens=config.generation_tokens)[0].tolist()
    generated_text = tokenizer.decode(generated)
    (artifact_dir / "sample_generation.txt").write_text(generated_text, encoding="utf-8")

    attention_tokens = sample_ids[: config.max_attention_tokens]
    attention_input = torch.tensor([attention_tokens], dtype=torch.long, device=device)
    _, _, attentions = model(attention_input, return_attentions=True)
    if attentions is None:
        raise RuntimeError("Attention collection failed")
    final_attention = attentions[-1][0].detach()
    labels = [tokenizer.token_label(token_id) for token_id in attention_tokens]
    plot_attention_heatmap(final_attention, labels, artifact_dir / "attention_heatmap.png")
    (artifact_dir / "attention_tokens.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")

    return generated_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a tiny Transformer for AML HM3.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--steps-per-epoch", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--vocab-size", type=int, default=320)
    parser.add_argument("--min-pair-count", type=int, default=2)
    parser.add_argument("--context-length", type=int, default=50)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--ff-multiplier", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-attention-tokens", type=int, default=24)
    parser.add_argument("--generation-tokens", type=int, default=200)
    parser.add_argument(
        "--position-encoding",
        choices=["sinusoidal", "rope", "none"],
        default="sinusoidal",
        help="Additive sinusoidal PE, rotary RoPE in attention, or no positional signal.",
    )
    parser.add_argument(
        "--rope-theta",
        type=float,
        default=10000.0,
        help="RoPE frequency base (only used when --position-encoding is rope).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help="Save under artifacts/<run-name>/ (ignored if --artifact-subdir is set).",
    )
    parser.add_argument(
        "--artifact-subdir",
        type=str,
        default="",
        help="Explicit path under artifacts/ for this run; overrides --run-name.",
    )
    parser.add_argument("--comparison-metrics", type=Path, default=None)
    parser.add_argument("--comparison-output-stem", type=str, default="")
    parser.add_argument(
        "--attention-snapshot-epochs",
        type=str,
        default="",
        help="Comma-separated epoch indices (e.g. 1,6,12,18) to save attention heatmaps "
        "and attention_evolution_mean_heads.png during training.",
    )
    return parser.parse_args()


def parse_attention_snapshot_epochs(raw: str, max_epoch: int) -> List[int]:
    if not raw.strip():
        return []
    epochs: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value < 1 or value > max_epoch:
            raise ValueError(f"Attention snapshot epoch {value} out of range 1..{max_epoch}")
        epochs.append(value)
    return sorted(set(epochs))


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    data_dir = project_root / "data"
    artifact_root = project_root / "artifacts"
    if args.artifact_subdir:
        artifact_dir = artifact_root / args.artifact_subdir
    elif args.run_name:
        artifact_dir = artifact_root / args.run_name
    else:
        artifact_dir = artifact_root

    config = TrainingConfig(
        seed=args.seed,
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        eval_batches=args.eval_batches,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        ff_multiplier=args.ff_multiplier,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        min_pair_count=args.min_pair_count,
        max_attention_tokens=args.max_attention_tokens,
        generation_tokens=args.generation_tokens,
        position_encoding=args.position_encoding,
        rope_theta=args.rope_theta,
    )

    if config.vocab_size > 500:
        raise ValueError("Assignment requires vocabulary size <= 500.")

    set_seed(config.seed)
    device = choose_device()
    apply_safe_backends(device)
    text = download_text(data_dir / "tiny_shakespeare.txt")

    tokenizer = BytePairTokenizer(vocab_size=config.vocab_size, min_pair_count=config.min_pair_count)
    token_ids = tokenizer.fit(text)
    token_tensor = torch.tensor(token_ids, dtype=torch.long)
    split_index = int(0.8 * len(token_tensor))
    train_tokens = token_tensor[:split_index]
    val_tokens = token_tensor[split_index:]

    if len(train_tokens) <= config.context_length + 1 or len(val_tokens) <= config.context_length + 1:
        raise RuntimeError("Tokenized dataset is too small for the configured context length.")

    snapshot_epochs = parse_attention_snapshot_epochs(args.attention_snapshot_epochs, config.epochs)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model, history, metrics, runtime_seconds = train_model(
        config,
        train_tokens,
        val_tokens,
        device,
        artifact_dir=artifact_dir,
        tokenizer=tokenizer,
        snapshot_epochs=snapshot_epochs,
    )

    tokenizer.save(artifact_dir / "tokenizer.json")
    torch.save(model.state_dict(), artifact_dir / "best_model.pt")
    save_history_csv(history, artifact_dir / "training_history.csv")
    loss_title = (
        f"PE={config.position_encoding}, ctx={config.context_length}, "
        f"d_model={config.d_model}, lr={config.learning_rate}"
    )
    plot_loss_curves(history, artifact_dir / "loss_curves.png", title_suffix=loss_title)
    generated_text = build_artifacts(model, tokenizer, val_tokens, config, device, artifact_dir)

    parameter_count = count_parameters(model)
    memory_footprint = collect_memory_footprint(device)
    artifacts_dict: Dict[str, str] = {
        "loss_curves": str(artifact_dir / "loss_curves.png"),
        "attention_heatmap": str(artifact_dir / "attention_heatmap.png"),
        "attention_tokens": str(artifact_dir / "attention_tokens.txt"),
        "history_csv": str(artifact_dir / "training_history.csv"),
        "sample_generation": str(artifact_dir / "sample_generation.txt"),
        "model_checkpoint": str(artifact_dir / "best_model.pt"),
        "tokenizer": str(artifact_dir / "tokenizer.json"),
        "metrics_file": str(artifact_dir / "metrics.json"),
        "summary_file": str(artifact_dir / "experiment_summary.txt"),
    }
    if snapshot_epochs:
        artifacts_dict["attention_evolution_mean_heads"] = str(artifact_dir / "attention_evolution_mean_heads.png")
    metrics_payload = {
        "student_name": "Yunchen Yuan",
        "uni": "yy3610",
        "device": str(device),
        "dataset_url": DATA_URL,
        "dataset_file": str(data_dir / "tiny_shakespeare.txt"),
        "token_count": int(len(token_tensor)),
        "train_token_count": int(len(train_tokens)),
        "val_token_count": int(len(val_tokens)),
        "learned_vocab_size": int(len(tokenizer.id_to_bytes)),
        "parameter_count": int(parameter_count),
        "runtime_seconds": runtime_seconds,
        "memory_footprint": memory_footprint,
        "config": asdict(config),
        "metrics": metrics,
        "artifacts": artifacts_dict,
    }
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    write_summary(
        artifact_dir / "experiment_summary.txt",
        config=config,
        metrics=metrics,
        runtime_seconds=runtime_seconds,
        parameter_count=parameter_count,
        sample_text=generated_text,
        artifact_dir=artifact_dir,
    )

    comparison_paths: Tuple[Path, Path] | None = None
    if args.comparison_metrics is not None:
        if not args.comparison_output_stem:
            raise ValueError("--comparison-output-stem is required when --comparison-metrics is set.")
        comparison_metrics_path = args.comparison_metrics
        if not comparison_metrics_path.is_absolute():
            comparison_metrics_path = project_root / comparison_metrics_path
        comparison_paths = write_comparison_artifacts(
            baseline_metrics_path=comparison_metrics_path,
            current_metrics_payload=metrics_payload,
            artifact_root=artifact_root,
            output_stem=args.comparison_output_stem,
        )

    print(f"Device: {device}")
    print(f"Vocabulary size: {len(tokenizer.id_to_bytes)}")
    print(f"Best validation perplexity: {metrics['best_validation_perplexity']:.2f}")
    print(f"Artifacts written to: {artifact_dir}")
    if comparison_paths is not None:
        print(f"Comparison artifacts written to: {comparison_paths[0]} and {comparison_paths[1]}")


if __name__ == "__main__":
    main()
