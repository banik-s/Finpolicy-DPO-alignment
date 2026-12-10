"""Batched 4-bit QLoRA DPO training script compatible with Google Colab T4 (15GB VRAM)."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.db import Database  # noqa: E402
from app.policy_rules import build_chat_messages  # noqa: E402


def format_dpo_prompt(prompt_text: str, tokenizer: Any) -> str:
    """Convert stored [SYSTEM]/[USER] prompt text into chat-template format."""
    text = prompt_text.strip()
    if text.startswith("[SYSTEM]\n") and "\n\n[USER]\n" in text:
        system_part, user_part = text.split("\n\n[USER]\n", 1)
        system_content = system_part[len("[SYSTEM]\n") :].strip()
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_part.strip()},
        ]
    else:
        messages = build_chat_messages(text)
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    )


def extract_telemetry(
    log_history: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract per-step DPO curves and summary statistics from Trainer log_history."""
    tracked_keys = (
        "step",
        "epoch",
        "loss",
        "rewards/chosen",
        "rewards/rejected",
        "rewards/margins",
        "rewards/accuracies",
        "logps/chosen",
        "logps/rejected",
        "grad_norm",
        "learning_rate",
    )
    steps: list[dict[str, Any]] = []
    for entry in log_history:
        if "loss" not in entry and "rewards/margins" not in entry:
            continue
        row = {key: entry[key] for key in tracked_keys if key in entry}
        if row:
            steps.append(row)

    summary: dict[str, Any] = {
        "num_logged_steps": len(steps),
        "initial_loss": steps[0].get("loss") if steps else None,
        "final_loss": steps[-1].get("loss") if steps else None,
        "final_rewards_chosen": steps[-1].get("rewards/chosen") if steps else None,
        "final_rewards_rejected": steps[-1].get("rewards/rejected") if steps else None,
        "final_rewards_margin": steps[-1].get("rewards/margins") if steps else None,
        "final_rewards_accuracy": steps[-1].get("rewards/accuracies") if steps else None,
    }
    return steps, summary


def _load_dpo_pairs(data_path: Path) -> list[dict[str, str]]:
    if not data_path.exists():
        raise FileNotFoundError(f"DPO dataset not found: {data_path}")
    pairs: list[dict[str, str]] = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            prompt = str(item.get("prompt", "")).strip()
            chosen = str(item.get("chosen", "")).strip()
            rejected = str(item.get("rejected", "")).strip()
            if prompt and chosen and rejected and chosen != rejected:
                pairs.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    if not pairs:
        raise ValueError(f"No valid (prompt, chosen, rejected) pairs found in {data_path}.")
    return pairs


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Run batched 4-bit QLoRA DPO training and log structured telemetry."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    data_path = _resolve_path(args.data_path)
    output_dir = _resolve_path(args.output_dir)
    history_path = _resolve_path(args.history_path)
    db_path = _resolve_path(args.db_path)

    raw_pairs = _load_dpo_pairs(data_path)
    print(f"Loaded {len(raw_pairs)} curated DPO pairs from {data_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    formatted_rows = [
        {
            "prompt": format_dpo_prompt(row["prompt"], tokenizer),
            "chosen": row["chosen"],
            "rejected": row["rejected"],
        }
        for row in raw_pairs
    ]
    train_dataset = Dataset.from_list(formatted_rows)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    candidate_dpo_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "beta": args.beta,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "fp16": True,
        "bf16": False,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "max_length": args.max_length,
        "max_prompt_length": args.max_prompt_length,
        "logging_steps": 5,
        "save_strategy": "no",
        "remove_unused_columns": False,
        "report_to": "none",
        "seed": args.seed,
    }
    valid_dpo_params = set(inspect.signature(DPOConfig.__init__).parameters.keys())
    filtered_dpo_kwargs = {
        k: v for k, v in candidate_dpo_kwargs.items() if k in valid_dpo_params
    }
    training_args = DPOConfig(**filtered_dpo_kwargs)

    trainer_params = set(inspect.signature(DPOTrainer.__init__).parameters.keys())
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "ref_model": None,
        "args": training_args,
        "train_dataset": train_dataset,
        "peft_config": lora_config,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**trainer_kwargs)
    trainer.train()

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved DPO LoRA adapter '{args.version}' to {output_dir}")

    steps, summary = extract_telemetry(trainer.state.log_history)
    telemetry_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": args.version,
        "model_id": args.model_id,
        "data_path": str(data_path),
        "output_dir": str(output_dir),
        "num_train_pairs": len(train_dataset),
        "hyperparameters": {
            "beta": args.beta,
            "learning_rate": args.lr,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "fp16": True,
            "bf16": False,
        },
        "summary": summary,
        "steps": steps,
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(telemetry_record) + "\n")
    print(f"Appended training telemetry to {history_path}")

    if not args.no_db:
        db = Database(db_path=db_path, registry_path=REPO_ROOT / "adapters" / "registry.json")
        db.init_db()
        db.register_adapter_version(
            version=args.version,
            adapter_path=str(output_dir),
            num_train_pairs=len(train_dataset),
            promoted=False,
            is_active=False,
        )
        print(f"Registered candidate '{args.version}' in SQLite (awaiting eval_gate.py)")

    return telemetry_record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train batched 4-bit QLoRA DPO adapter on Colab T4.")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data_path", type=str, default="data/curated_dpo_pairs.jsonl")
    parser.add_argument("--output_dir", type=str, default="adapters/v1")
    parser.add_argument("--version", type=str, default="v1")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=768)
    parser.add_argument("--max_prompt_length", type=int, default=512)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--history_path", type=str, default="logs/training_history.jsonl")
    parser.add_argument("--db_path", type=str, default="logs/app.db")
    parser.add_argument("--no_db", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_training(parse_args())

