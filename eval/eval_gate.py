"""Automated pre-promotion evaluation gate comparing candidate LoRA adapter vs v0_base."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.inference import InferenceEngine  # noqa: E402
from app.policy_rules import (  # noqa: E402
    build_chat_messages,
    compute_dataset_metrics,
    score_prediction,
)

NET_WIN_RATE_UPLIFT_MIN: float = 0.15
REGRESSION_TOLERANCE: float = 0.02


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def compute_pairwise_results(
    base_preds: list[str],
    cand_preds: list[str],
    ground_truths: list[dict[str, Any]],
    *,
    ids: list[str] | None = None,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """Compare candidate vs baseline per example using deterministic 0-5 rubric scores."""
    n = len(ground_truths)
    if not (len(base_preds) == len(cand_preds) == n):
        raise ValueError("Prediction and ground truth lists must have identical lengths.")
    if n == 0:
        return {
            "num_examples": 0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "win_rate": 0.0,
            "tie_rate": 0.0,
            "loss_rate": 0.0,
            "net_win_rate": 0.0,
            "examples": [],
        }

    wins = ties = losses = 0
    examples: list[dict[str, Any]] = []
    for idx in range(n):
        base_score_info = score_prediction(base_preds[idx], ground_truths[idx])
        cand_score_info = score_prediction(cand_preds[idx], ground_truths[idx])
        b_score = base_score_info["composite_score"]
        c_score = cand_score_info["composite_score"]

        if c_score > b_score:
            outcome = "win"
            wins += 1
        elif c_score < b_score:
            outcome = "loss"
            losses += 1
        else:
            outcome = "tie"
            ties += 1

        examples.append(
            {
                "id": ids[idx] if ids else f"EX-{idx + 1:03d}",
                "category": categories[idx] if categories else "unknown",
                "outcome": outcome,
                "base_score": b_score,
                "cand_score": c_score,
                "base_output": base_preds[idx],
                "cand_output": cand_preds[idx],
                "ground_truth": ground_truths[idx],
            }
        )

    win_rate = round(wins / n, 4)
    tie_rate = round(ties / n, 4)
    loss_rate = round(losses / n, 4)
    net_win_rate = round(win_rate - loss_rate, 4)
    return {
        "num_examples": n,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate": win_rate,
        "tie_rate": tie_rate,
        "loss_rate": loss_rate,
        "net_win_rate": net_win_rate,
        "examples": examples,
    }


def evaluate_promotion_gate(
    base_fail_metrics: dict[str, Any],
    cand_fail_metrics: dict[str, Any],
    pairwise: dict[str, Any],
    base_reg_metrics: dict[str, Any],
    cand_reg_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Enforce Section 9 automated promotion criteria."""
    composite_improved = (
        cand_fail_metrics["mean_composite_score"] > base_fail_metrics["mean_composite_score"]
    )
    net_uplift = round(pairwise["win_rate"] - pairwise["loss_rate"], 6)
    net_win_rate_passed = net_uplift >= (NET_WIN_RATE_UPLIFT_MIN - 1e-9)
    reg_delta = round(cand_reg_metrics["pass_rate"] - base_reg_metrics["pass_rate"], 6)
    regression_guard_passed = reg_delta >= (-REGRESSION_TOLERANCE - 1e-9)

    promoted = composite_improved and net_win_rate_passed and regression_guard_passed
    return {
        "promoted": promoted,
        "verdict": "PROMOTE" if promoted else "BLOCK",
        "checks": {
            "composite_improved": composite_improved,
            "net_win_rate_passed": net_win_rate_passed,
            "regression_guard_passed": regression_guard_passed,
        },
        "thresholds": {
            "min_net_win_rate_uplift": NET_WIN_RATE_UPLIFT_MIN,
            "max_regression_drop": REGRESSION_TOLERANCE,
        },
    }


def format_markdown_report(
    version: str,
    base_fail: dict[str, Any],
    cand_fail: dict[str, Any],
    pairwise: dict[str, Any],
    base_reg: dict[str, Any],
    cand_reg: dict[str, Any],
    gate: dict[str, Any],
) -> str:
    """Format a clean Markdown comparison report for CLI output."""
    lines = [
        f"## Evaluation Gate Report: `v0_base` vs `{version}`",
        "",
        "### Held-Out Failure Set",
        f"| Metric | `v0_base` | `{version}` | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]
    rows = [
        ("JSON Schema Validity", "json_valid_rate", True),
        ("GL Code Accuracy", "gl_accuracy", True),
        ("Status Accuracy", "status_accuracy", True),
        ("VAT Accuracy", "vat_accuracy", True),
        ("Policy Flag Macro-F1", "policy_flag_macro_f1", True),
        ("Exact Pass Rate", "pass_rate", True),
        ("Mean Composite Score (0-5)", "mean_composite_score", False),
    ]
    for label, key, is_pct in rows:
        b_val = float(base_fail[key])
        c_val = float(cand_fail[key])
        delta = c_val - b_val
        if is_pct:
            lines.append(f"| {label} | {b_val * 100:.1f}% | {c_val * 100:.1f}% | {delta * 100:+.1f}% |")
        else:
            lines.append(f"| {label} | {b_val:.2f} | {c_val:.2f} | {delta:+.2f} |")

    lines.extend(
        [
            "",
            "### Held-Out Regression Set",
            f"| Metric | `v0_base` | `{version}` | Delta |",
            "| :--- | :---: | :---: | :---: |",
            (
                f"| Standard Pass Rate | {base_reg['pass_rate'] * 100:.1f}% | "
                f"{cand_reg['pass_rate'] * 100:.1f}% | "
                f"{(cand_reg['pass_rate'] - base_reg['pass_rate']) * 100:+.1f}% |"
            ),
            (
                f"| JSON Schema Validity | {base_reg['json_valid_rate'] * 100:.1f}% | "
                f"{cand_reg['json_valid_rate'] * 100:.1f}% | "
                f"{(cand_reg['json_valid_rate'] - base_reg['json_valid_rate']) * 100:+.1f}% |"
            ),
            "",
            "### Pairwise Comparison & Promotion Verdict",
            (
                f"- **Pairwise ({pairwise['num_examples']} failures):** "
                f"{pairwise['wins']} wins ({pairwise['win_rate'] * 100:.1f}%), "
                f"{pairwise['ties']} ties ({pairwise['tie_rate'] * 100:.1f}%), "
                f"{pairwise['losses']} losses ({pairwise['loss_rate'] * 100:.1f}%)"
            ),
            f"- **Net Win-Rate Uplift:** `{pairwise['net_win_rate'] * 100:+.1f}%` (required `>= +15.0%`)",
            f"- **Gate Checks:** `{gate['checks']}`",
            f"- **Promotion Verdict:** **`{gate['verdict']}`**",
        ]
    )
    return "\n".join(lines)


def _generate_hf_batches(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    *,
    batch_size: int,
    max_new_tokens: int,
    use_cuda: bool,
) -> list[str]:
    import torch

    prompts = [
        tokenizer.apply_chat_template(
            build_chat_messages(rec["expense_input"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        for rec in records
    ]
    outputs: list[str] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True)
        if use_cuda:
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        for row_ids in generated:
            outputs.append(tokenizer.decode(row_ids[input_len:], skip_special_tokens=True).strip())
    return outputs


def _run_real_eval_generation(
    *,
    model_id: str,
    candidate_adapter: Path,
    fail_records: list[dict[str, Any]],
    reg_records: list[dict[str, Any]],
    batch_size: int,
    max_new_tokens: int,
) -> tuple[list[str], list[str], list[str], list[str]]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not (candidate_adapter / "adapter_config.json").exists():
        raise FileNotFoundError(f"Candidate adapter not found at {candidate_adapter}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
        )
    base_model.eval()

    print("Running v0_base evaluation on held-out sets...")
    base_fail_preds = _generate_hf_batches(
        base_model, tokenizer, fail_records,
        batch_size=batch_size, max_new_tokens=max_new_tokens, use_cuda=use_cuda,
    )
    base_reg_preds = _generate_hf_batches(
        base_model, tokenizer, reg_records,
        batch_size=batch_size, max_new_tokens=max_new_tokens, use_cuda=use_cuda,
    )

    print(f"Loading candidate adapter from {candidate_adapter}...")
    cand_model = PeftModel.from_pretrained(base_model, str(candidate_adapter))
    cand_model.eval()
    cand_fail_preds = _generate_hf_batches(
        cand_model, tokenizer, fail_records,
        batch_size=batch_size, max_new_tokens=max_new_tokens, use_cuda=use_cuda,
    )
    cand_reg_preds = _generate_hf_batches(
        cand_model, tokenizer, reg_records,
        batch_size=batch_size, max_new_tokens=max_new_tokens, use_cuda=use_cuda,
    )
    return base_fail_preds, base_reg_preds, cand_fail_preds, cand_reg_preds


def _run_mock_eval_generation(
    *,
    model_id: str,
    version: str,
    fail_records: list[dict[str, Any]],
    reg_records: list[dict[str, Any]],
) -> tuple[list[str], list[str], list[str], list[str]]:
    cfg = get_settings()
    engine = InferenceEngine(
        settings=type(cfg)(**{**cfg.__dict__, "base_model_id": model_id, "mock_mode": True}),
        active_version="v0_base",
    )
    base_fail = [engine.predict(r["expense_input"], version_override="v0_base")[0] for r in fail_records]
    base_reg = [engine.predict(r["expense_input"], version_override="v0_base")[0] for r in reg_records]
    cand_fail = [engine.predict(r["expense_input"], version_override=version)[0] for r in fail_records]
    cand_reg = [engine.predict(r["expense_input"], version_override=version)[0] for r in reg_records]
    return base_fail, base_reg, cand_fail, cand_reg


def _run_optional_llm_judge(
    pairwise_examples: list[dict[str, Any]],
    fail_records: list[dict[str, Any]],
) -> dict[str, Any] | None:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("Warning: --use_llm_judge requested but OPENAI_API_KEY is unset; using deterministic rubric only.")
        return None
    import httpx

    judged = wins = ties = losses = 0
    for ex, rec in zip(pairwise_examples[:10], fail_records[:10]):
        if ex["base_output"] == ex["cand_output"]:
            continue
        prompt_ab = (
            f"Expense:\n{rec['expense_input']}\n\nGround Truth:\n{json.dumps(rec['ground_truth'])}\n\n"
            f"Response A:\n{ex['base_output']}\n\nResponse B:\n{ex['cand_output']}\n\n"
            "Which response (A, B, or TIE) better matches the policy ground truth? Reply with A, B, or TIE only."
        )
        prompt_ba = (
            f"Expense:\n{rec['expense_input']}\n\nGround Truth:\n{json.dumps(rec['ground_truth'])}\n\n"
            f"Response A:\n{ex['cand_output']}\n\nResponse B:\n{ex['base_output']}\n\n"
            "Which response (A, B, or TIE) better matches the policy ground truth? Reply with A, B, or TIE only."
        )
        votes: list[str] = []
        for p in (prompt_ab, prompt_ba):
            r = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": p}], "temperature": 0},
                timeout=30.0,
            )
            r.raise_for_status()
            votes.append(r.json()["choices"][0]["message"]["content"].strip().upper())
        judged += 1
        if votes[0] == "B" and votes[1] == "A":
            wins += 1
        elif votes[0] == "A" and votes[1] == "B":
            losses += 1
        else:
            ties += 1
    return {"judged": judged, "wins": wins, "ties": ties, "losses": losses}


def run_eval_gate(args: argparse.Namespace) -> dict[str, Any]:
    """Run held-out evaluation, determine promotion verdict, and save report + DB metrics."""
    fail_records = _load_jsonl(_resolve_path(args.failure_set))
    reg_records = _load_jsonl(_resolve_path(args.regression_set))
    candidate_adapter = _resolve_path(args.candidate_adapter)
    db_path = _resolve_path(args.db_path)
    output_json = (
        _resolve_path(args.output_json)
        if args.output_json
        else REPO_ROOT / "logs" / f"eval_{args.version}_vs_base.json"
    )

    if args.mock:
        base_fail_preds, base_reg_preds, cand_fail_preds, cand_reg_preds = _run_mock_eval_generation(
            model_id=args.model_id,
            version=args.version,
            fail_records=fail_records,
            reg_records=reg_records,
        )
    else:
        base_fail_preds, base_reg_preds, cand_fail_preds, cand_reg_preds = _run_real_eval_generation(
            model_id=args.model_id,
            candidate_adapter=candidate_adapter,
            fail_records=fail_records,
            reg_records=reg_records,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )

    fail_gts = [r["ground_truth"] for r in fail_records]
    reg_gts = [r["ground_truth"] for r in reg_records]

    base_fail_metrics = compute_dataset_metrics(base_fail_preds, fail_gts)
    cand_fail_metrics = compute_dataset_metrics(cand_fail_preds, fail_gts)
    base_reg_metrics = compute_dataset_metrics(base_reg_preds, reg_gts)
    cand_reg_metrics = compute_dataset_metrics(cand_reg_preds, reg_gts)

    pairwise = compute_pairwise_results(
        base_fail_preds,
        cand_fail_preds,
        fail_gts,
        ids=[r["id"] for r in fail_records],
        categories=[r.get("category", "unknown") for r in fail_records],
    )
    gate = evaluate_promotion_gate(
        base_fail_metrics,
        cand_fail_metrics,
        pairwise,
        base_reg_metrics,
        cand_reg_metrics,
    )

    llm_judge_summary = None
    if args.use_llm_judge:
        llm_judge_summary = _run_optional_llm_judge(pairwise["examples"], fail_records)

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": args.version,
        "model_id": args.model_id,
        "candidate_adapter": str(candidate_adapter),
        "mock": args.mock,
        "baseline_failure_metrics": base_fail_metrics,
        "candidate_failure_metrics": cand_fail_metrics,
        "baseline_regression_metrics": base_reg_metrics,
        "candidate_regression_metrics": cand_reg_metrics,
        "pairwise": {k: v for k, v in pairwise.items() if k != "examples"},
        "gate": gate,
        "llm_judge": llm_judge_summary,
        "predictions": pairwise["examples"],
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not args.no_db:
        db = Database(db_path=db_path, registry_path=REPO_ROOT / "adapters" / "registry.json")
        db.init_db()
        existing = db.get_adapter(args.version)
        num_pairs = existing["num_train_pairs"] if existing else 0
        db.register_adapter_version(
            version=args.version,
            adapter_path=str(candidate_adapter),
            num_train_pairs=num_pairs,
            eval_win_rate=pairwise["win_rate"],
            eval_json_valid_rate=cand_fail_metrics["json_valid_rate"],
            eval_gl_accuracy=cand_fail_metrics["gl_accuracy"],
            eval_policy_f1=cand_fail_metrics["policy_flag_macro_f1"],
            eval_regression_pass_rate=cand_reg_metrics["pass_rate"],
            promoted=gate["promoted"],
            is_active=False,
        )

    markdown = format_markdown_report(
        args.version,
        base_fail_metrics,
        cand_fail_metrics,
        pairwise,
        base_reg_metrics,
        cand_reg_metrics,
        gate,
    )
    print(markdown)
    print(f"\nSaved evaluation report to {output_json}")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated pre-promotion evaluation gate.")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--candidate_adapter", type=str, default="adapters/v1")
    parser.add_argument("--version", type=str, default="v1")
    parser.add_argument("--failure_set", type=str, default="data/eval_failure_set.jsonl")
    parser.add_argument("--regression_set", type=str, default="data/eval_regression_set.jsonl")
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--db_path", type=str, default="logs/app.db")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--use_llm_judge", action="store_true")
    parser.add_argument("--no_db", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_eval_gate(parse_args())

