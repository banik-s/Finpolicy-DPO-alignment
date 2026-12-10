"""Phase 5 verification tests (syntax, T4 guardrails, eval gate logic, and mock dry-runs)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import nbformat

from app.policy_rules import validate_schema
from eval.eval_gate import (
    compute_pairwise_results,
    evaluate_promotion_gate,
    parse_args as parse_eval_args,
    run_eval_gate,
)
from eval.plot_results import generate_plots, parse_args as parse_plot_args
from scripts.collect_baseline_failures import (
    collect_failures,
    parse_args as parse_collect_args,
)
from training.train_dpo import extract_telemetry, format_dpo_prompt

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_phase5_scripts_compile_cleanly() -> None:
    scripts = [
        REPO_ROOT / "scripts" / "collect_baseline_failures.py",
        REPO_ROOT / "training" / "train_dpo.py",
        REPO_ROOT / "eval" / "eval_gate.py",
        REPO_ROOT / "eval" / "plot_results.py",
    ]
    for script in scripts:
        proc = subprocess.run(
            [sys.executable, "-m", "py_compile", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"py_compile failed for {script}: {proc.stderr}"


def test_train_dpo_t4_guardrails_and_helpers() -> None:
    source = (REPO_ROOT / "training" / "train_dpo.py").read_text(encoding="utf-8")
    assert '"fp16": True' in source
    assert '"bf16": False' in source
    assert "bf16=True" not in source
    assert '"bf16": True' not in source
    assert '"ref_model": None' in source
    assert '"optim": "paged_adamw_8bit"' in source

    class _DummyTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "|".join(f"{m['role']}:{m['content']}" for m in messages)

    formatted = format_dpo_prompt("[SYSTEM]\nSys rule\n\n[USER]\nTx 123", _DummyTokenizer())
    assert formatted == "system:Sys rule|user:Tx 123"

    steps, summary = extract_telemetry(
        [
            {"step": 5, "loss": 0.69, "rewards/chosen": 0.1, "rewards/rejected": -0.1, "rewards/margins": 0.2, "rewards/accuracies": 0.6},
            {"step": 10, "loss": 0.41, "rewards/chosen": 0.5, "rewards/rejected": -0.4, "rewards/margins": 0.9, "rewards/accuracies": 0.9},
            {"train_runtime": 12.3},
        ]
    )
    assert len(steps) == 2
    assert summary["initial_loss"] == 0.69
    assert summary["final_loss"] == 0.41
    assert summary["final_rewards_margin"] == 0.9


def test_evaluate_promotion_gate_promote_and_block_cases() -> None:
    base_fail = {"mean_composite_score": 3.0}
    cand_fail = {"mean_composite_score": 4.6}
    base_reg = {"pass_rate": 1.0}
    cand_reg = {"pass_rate": 1.0}

    promote_gate = evaluate_promotion_gate(
        base_fail, cand_fail, {"win_rate": 0.50, "loss_rate": 0.05}, base_reg, cand_reg
    )
    assert promote_gate["promoted"] is True
    assert promote_gate["verdict"] == "PROMOTE"

    # Blocked: net win rate uplift < 0.15
    low_uplift = evaluate_promotion_gate(
        base_fail, cand_fail, {"win_rate": 0.20, "loss_rate": 0.10}, base_reg, cand_reg
    )
    assert low_uplift["promoted"] is False
    assert low_uplift["verdict"] == "BLOCK"
    assert low_uplift["checks"]["net_win_rate_passed"] is False

    # Blocked: regression pass rate dropped > 0.02
    reg_drop = evaluate_promotion_gate(
        base_fail, cand_fail, {"win_rate": 0.50, "loss_rate": 0.05}, base_reg, {"pass_rate": 0.90}
    )
    assert reg_drop["promoted"] is False
    assert reg_drop["checks"]["regression_guard_passed"] is False

    # Blocked: no composite score improvement
    no_improve = evaluate_promotion_gate(
        base_fail, {"mean_composite_score": 3.0}, {"win_rate": 0.50, "loss_rate": 0.05}, base_reg, cand_reg
    )
    assert no_improve["promoted"] is False
    assert no_improve["checks"]["composite_improved"] is False


def test_collect_baseline_failures_mock_dry_run(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "curated_dpo_pairs.jsonl"
    db_path = tmp_path / "app.db"
    args = parse_collect_args(
        [
            "--train_pool", str(REPO_ROOT / "data" / "seed_train_pool.jsonl"),
            "--output_jsonl", str(out_jsonl),
            "--db_path", str(db_path),
            "--max_samples", "40",
            "--auto_promote",
            "--mock",
        ]
    )
    summary = collect_failures(args)
    assert summary["total_evaluated"] == 40
    assert summary["num_failures"] > 0
    assert out_jsonl.exists()

    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == summary["num_failures"]
    for pair in lines:
        assert set(pair.keys()) == {"prompt", "chosen", "rejected"}
        assert validate_schema(pair["chosen"]).is_valid


def test_eval_gate_and_plot_results_mock_dry_run(tmp_path: Path) -> None:
    eval_json = tmp_path / "eval_v1_vs_base.json"
    db_path = tmp_path / "app.db"
    cand_dir = tmp_path / "adapters" / "v1"
    cand_dir.mkdir(parents=True, exist_ok=True)
    (cand_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct"}),
        encoding="utf-8",
    )

    eval_args = parse_eval_args(
        [
            "--candidate_adapter", str(cand_dir),
            "--version", "v1",
            "--output_json", str(eval_json),
            "--db_path", str(db_path),
            "--mock",
        ]
    )
    report = run_eval_gate(eval_args)
    assert eval_json.exists()
    assert report["gate"]["promoted"] is True
    assert report["gate"]["verdict"] == "PROMOTE"
    assert report["pairwise"]["net_win_rate"] >= 0.15
    assert report["candidate_regression_metrics"]["pass_rate"] == 1.0

    # Mock training_history.jsonl + dry-run plot_results.py
    history_path = tmp_path / "training_history.jsonl"
    history_entry = {
        "version": "v1",
        "steps": [
            {"step": 5, "loss": 0.68, "rewards/chosen": 0.12, "rewards/rejected": -0.10, "rewards/margins": 0.22},
            {"step": 10, "loss": 0.45, "rewards/chosen": 0.44, "rewards/rejected": -0.35, "rewards/margins": 0.79},
            {"step": 15, "loss": 0.29, "rewards/chosen": 0.71, "rewards/rejected": -0.58, "rewards/margins": 1.29},
        ],
    }
    history_path.write_text(json.dumps(history_entry) + "\n", encoding="utf-8")

    assets_dir = tmp_path / "assets"
    plot_args = parse_plot_args(
        [
            "--history_path", str(history_path),
            "--eval_json", str(eval_json),
            "--output_dir", str(assets_dir),
            "--version", "v1",
        ]
    )
    saved = generate_plots(plot_args)
    assert len(saved) == 2
    for img_path in saved:
        assert img_path.exists()
        assert img_path.stat().st_size > 10_000


def test_colab_notebook_is_valid_and_wires_pipeline() -> None:
    nb_path = REPO_ROOT / "notebooks" / "colab_dpo_pipeline.ipynb"
    assert nb_path.exists()
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    full_text = "\n".join(cell["source"] for cell in nb["cells"])
    assert "requirements-colab.txt" in full_text
    assert "collect_baseline_failures.py" in full_text
    assert "training/train_dpo.py" in full_text
    assert "eval/eval_gate.py" in full_text
    assert "eval/plot_results.py" in full_text

