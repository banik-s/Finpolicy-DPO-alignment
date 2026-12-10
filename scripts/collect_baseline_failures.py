"""Collect real base-model (v0_base) failures on seed_train_pool.jsonl for DPO curation."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.inference import InferenceEngine  # noqa: E402
from app.policy_rules import build_chat_messages, score_prediction, validate_schema  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _infer_failure_tag(score_info: dict[str, Any], ground_truth: dict[str, Any]) -> str:
    if not score_info["schema_valid"]:
        return "BAD_JSON"
    gt_flags = set(ground_truth.get("policy_flags", []))
    pred_flags = set(score_info.get("predicted_flags", []))
    missing_flags = gt_flags - pred_flags
    if "SUSPECTED_SPLIT_SPEND" in missing_flags:
        return "MISSED_SPLIT_SPEND"
    if "VAT_MISMATCH_OR_MISSING_TRN" in missing_flags or not score_info["vat_match"]:
        return "VAT_MATH_ERROR"
    if not score_info["gl_match"]:
        return "WRONG_GL"
    return "MISSED_POLICY_BREACH"


def _run_batched_hf_generation(
    records: list[dict[str, Any]],
    *,
    model_id: str,
    batch_size: int,
    max_new_tokens: int,
) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
        )
    model.eval()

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
        batch_prompts = prompts[start : start + batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True)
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
            text = tokenizer.decode(row_ids[input_len:], skip_special_tokens=True).strip()
            outputs.append(text)
        print(f"Evaluated {min(start + batch_size, len(prompts))}/{len(prompts)} examples...")
    return outputs


def _run_mock_generation(records: list[dict[str, Any]], model_id: str) -> list[str]:
    cfg = get_settings()
    engine = InferenceEngine(
        settings=type(cfg)(**{**cfg.__dict__, "base_model_id": model_id, "mock_mode": True}),
        active_version="v0_base",
    )
    outputs: list[str] = []
    for rec in records:
        raw, _, _ = engine.predict(rec["expense_input"], version_override="v0_base")
        outputs.append(raw)
    return outputs


def collect_failures(args: argparse.Namespace) -> dict[str, Any]:
    train_pool_path = Path(args.train_pool)
    if not train_pool_path.is_absolute():
        train_pool_path = REPO_ROOT / train_pool_path
    output_jsonl = Path(args.output_jsonl)
    if not output_jsonl.is_absolute():
        output_jsonl = REPO_ROOT / output_jsonl
    db_path = Path(args.db_path)
    if not db_path.is_absolute():
        db_path = REPO_ROOT / db_path

    records = _load_jsonl(train_pool_path)
    if args.max_samples is not None:
        records = records[: args.max_samples]

    if args.mock:
        predictions = _run_mock_generation(records, args.model_id)
    else:
        predictions = _run_batched_hf_generation(
            records,
            model_id=args.model_id,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )

    db: Database | None = None
    if not args.no_db:
        db = Database(db_path=db_path)
        db.init_db()

    mined_pairs: list[dict[str, str]] = []
    failures_by_cat: Counter[str] = Counter()
    failures_by_tag: Counter[str] = Counter()

    for rec, raw_output in zip(records, predictions):
        score_info = score_prediction(raw_output, rec["ground_truth"])
        if score_info["composite_score"] >= args.score_threshold:
            continue

        chosen_json = json.dumps(rec["ground_truth"], ensure_ascii=False)
        validation = validate_schema(chosen_json)
        if not validation.is_valid:
            raise RuntimeError(f"Ground truth failed validation for {rec['id']}: {validation.errors}")

        tag = _infer_failure_tag(score_info, rec["ground_truth"])
        failures_by_cat[rec.get("category", "unknown")] += 1
        failures_by_tag[tag] += 1

        if db is not None:
            fb = db.insert_feedback(
                adapter_version="v0_base",
                prompt=rec["prompt"],
                model_response=raw_output,
                thumbs_up=False,
                suggested_correction=chosen_json,
                failure_tag=tag,
            )
            if args.auto_promote:
                db.promote_feedback(int(fb["id"]), chosen_json)

        mined_pairs.append(
            {
                "prompt": rec["prompt"],
                "chosen": chosen_json,
                "rejected": raw_output,
            }
        )

    if args.auto_promote:
        if db is not None:
            exported_count, exported_path = db.export_curated_dpo_jsonl(output_jsonl)
        else:
            output_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with output_jsonl.open("w", encoding="utf-8", newline="\n") as f:
                for pair in mined_pairs:
                    f.write(json.dumps(pair, ensure_ascii=False) + "\n")
            exported_count, exported_path = len(mined_pairs), output_jsonl
    else:
        exported_count, exported_path = 0, output_jsonl

    total = len(records)
    num_failures = len(mined_pairs)
    failure_rate = round(num_failures / total, 4) if total else 0.0

    print("\n=== Baseline Failure Mining Summary ===")
    print(f"Model: {args.model_id} ({'mock' if args.mock else 'real'})")
    print(f"Evaluated: {total} | Failures Mined: {num_failures} ({failure_rate * 100:.1f}%)")
    print(f"By Category: {dict(sorted(failures_by_cat.items()))}")
    print(f"By Failure Tag: {dict(sorted(failures_by_tag.items()))}")
    if args.auto_promote:
        print(f"Auto-Promoted DPO Pairs Written: {exported_count} -> {exported_path}")

    return {
        "total_evaluated": total,
        "num_failures": num_failures,
        "failure_rate": failure_rate,
        "by_category": dict(failures_by_cat),
        "by_failure_tag": dict(failures_by_tag),
        "exported_count": exported_count,
        "output_jsonl": str(exported_path),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mine base model failures on seed_train_pool.jsonl.")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train_pool", type=str, default="data/seed_train_pool.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="data/curated_dpo_pairs.jsonl")
    parser.add_argument("--db_path", type=str, default="logs/app.db")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--score_threshold", type=float, default=5.0)
    parser.add_argument("--auto_promote", action="store_true")
    parser.add_argument("--no_db", action="store_true")
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    collect_failures(parse_args())

