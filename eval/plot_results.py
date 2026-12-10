"""Generate Matplotlib benchmark charts for DPO training telemetry and eval gate results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def _load_training_run(history_path: Path, version: str) -> dict[str, Any]:
    if not history_path.exists():
        raise FileNotFoundError(f"Training history not found: {history_path}")
    entries = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not entries:
        raise ValueError(f"Training history is empty: {history_path}")
    matching = [e for e in entries if e.get("version") == version]
    return matching[-1] if matching else entries[-1]


def plot_training_curves(run: dict[str, Any], output_path: Path) -> Path:
    """Plot DPO loss and reward margin curves to a 300-DPI PNG."""
    steps = run.get("steps", [])
    if not steps:
        raise ValueError("Selected training_history.jsonl entry contains no step telemetry.")

    x = [s.get("step", i + 1) for i, s in enumerate(steps)]
    losses = [s.get("loss") for s in steps]
    chosen = [s.get("rewards/chosen") for s in steps]
    rejected = [s.get("rewards/rejected") for s in steps]
    margins = [s.get("rewards/margins") for s in steps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)
    version = run.get("version", "v1")

    ax1.plot(x, losses, marker="o", linewidth=2, color="#2563eb", label="DPO Loss")
    ax1.set_title(f"DPO Training Loss ({version})")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    if any(v is not None for v in chosen):
        ax2.plot(x, chosen, marker="o", linewidth=1.8, color="#16a34a", label="Rewards Chosen")
    if any(v is not None for v in rejected):
        ax2.plot(x, rejected, marker="s", linewidth=1.8, color="#dc2626", label="Rewards Rejected")
    if any(v is not None for v in margins):
        ax2.plot(x, margins, marker="^", linewidth=2.2, color="#7c3aed", label="Reward Margin")
    ax2.set_title(f"DPO Reward Separation ({version})")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Reward")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_eval_comparison(eval_report: dict[str, Any], output_path: Path) -> Path:
    """Plot v0_base vs candidate eval metrics and pairwise win/tie/loss distribution."""
    version = eval_report.get("version", "v1")
    b_fail = eval_report["baseline_failure_metrics"]
    c_fail = eval_report["candidate_failure_metrics"]
    b_reg = eval_report["baseline_regression_metrics"]
    c_reg = eval_report["candidate_regression_metrics"]
    pairwise = eval_report["pairwise"]
    gate = eval_report["gate"]

    labels = [
        "Schema\nValid",
        "GL Code\nAcc",
        "Status\nAcc",
        "Policy\nMacro-F1",
        "Regression\nPass",
    ]
    base_vals = [
        b_fail["json_valid_rate"] * 100,
        b_fail["gl_accuracy"] * 100,
        b_fail["status_accuracy"] * 100,
        b_fail["policy_flag_macro_f1"] * 100,
        b_reg["pass_rate"] * 100,
    ]
    cand_vals = [
        c_fail["json_valid_rate"] * 100,
        c_fail["gl_accuracy"] * 100,
        c_fail["status_accuracy"] * 100,
        c_fail["policy_flag_macro_f1"] * 100,
        c_reg["pass_rate"] * 100,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.5, 1.0]})

    x = list(range(len(labels)))
    width = 0.36
    bars_base = ax1.bar([i - width / 2 for i in x], base_vals, width, label="v0_base", color="#94a3b8")
    bars_cand = ax1.bar([i + width / 2 for i in x], cand_vals, width, label=version, color="#2563eb")
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title(f"Held-Out Benchmark: v0_base vs {version}")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()

    for bars in (bars_base, bars_cand):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    pw_labels = ["Win", "Tie", "Loss"]
    pw_vals = [
        pairwise["win_rate"] * 100,
        pairwise["tie_rate"] * 100,
        pairwise["loss_rate"] * 100,
    ]
    pw_colors = ["#16a34a", "#64748b", "#dc2626"]
    pw_bars = ax2.bar(pw_labels, pw_vals, color=pw_colors, width=0.55)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title(
        f"Pairwise Failures | Net: {pairwise['net_win_rate'] * 100:+.1f}% | {gate['verdict']}"
    )
    ax2.grid(axis="y", alpha=0.3)
    for bar in pw_bars:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def generate_plots(args: argparse.Namespace) -> list[Path]:
    output_dir = _resolve_path(args.output_dir)
    history_path = _resolve_path(args.history_path)
    eval_json = _resolve_path(args.eval_json)

    saved: list[Path] = []
    if history_path.exists():
        run = _load_training_run(history_path, args.version)
        saved.append(plot_training_curves(run, output_dir / "dpo_training_curves.png"))
        print(f"Saved {saved[-1]}")

    if eval_json.exists():
        report = json.loads(eval_json.read_text(encoding="utf-8"))
        saved.append(plot_eval_comparison(report, output_dir / "eval_comparison.png"))
        print(f"Saved {saved[-1]}")

    if not saved:
        raise FileNotFoundError(
            f"Neither {history_path} nor {eval_json} exists; nothing to plot."
        )
    return saved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate benchmark charts for DPO training & eval.")
    parser.add_argument("--history_path", type=str, default="logs/training_history.jsonl")
    parser.add_argument("--eval_json", type=str, default="logs/eval_v1_vs_base.json")
    parser.add_argument("--output_dir", type=str, default="assets")
    parser.add_argument("--version", type=str, default="v1")
    return parser.parse_args(argv)


if __name__ == "__main__":
    generate_plots(parse_args())

