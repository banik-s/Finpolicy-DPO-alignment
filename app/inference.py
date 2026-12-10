"""Thread-safe model inference and LoRA adapter hot-reload engine."""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from app.config import (
    MEAL_CAP_USD,
    SPLIT_SPEND_THRESHOLD_USD,
    VAT_TRN_REQUIRED_MIN_USD,
    Settings,
    detect_device,
)
from app.policy_rules import build_chat_messages, is_valid_trn, is_vat_math_valid


def _extract_field(text: str, label: str) -> str:
    match = re.search(rf"^{re.escape(label)}:\s*(.+)$", text, flags=re.IGNORECASE | re.MULTILINE)
    return match.group(1).strip() if match else ""


def _parse_expense_fields(expense_input: str) -> dict[str, Any]:
    merchant = _extract_field(expense_input, "Merchant")
    line_items = _extract_field(expense_input, "Line Items")
    trn = _extract_field(expense_input, "Merchant TRN")
    tags = _extract_field(expense_input, "Tags").lower()
    history = _extract_field(expense_input, "Recent 24h Merchant History")
    date_line = _extract_field(expense_input, "Date")

    subtotal = vat = total = None
    amounts_match = re.search(
        r"Subtotal:\s*\$?([0-9]+(?:\.[0-9]+)?)\s*\|\s*VAT:\s*\$?([0-9]+(?:\.[0-9]+)?)\s*\|\s*Total:\s*\$?([0-9]+(?:\.[0-9]+)?)",
        expense_input,
        flags=re.IGNORECASE,
    )
    if amounts_match:
        subtotal = float(amounts_match.group(1))
        vat = float(amounts_match.group(2))
        total = float(amounts_match.group(3))
    else:
        fallback_total = re.search(r"\$([0-9]+(?:\.[0-9]+)?)", expense_input)
        if fallback_total:
            total = float(fallback_total.group(1))
            subtotal = total
            vat = 0.0

    is_weekend = bool(re.search(r"\((Sat|Sun)\)", date_line, flags=re.IGNORECASE))

    prior_amount = None
    prior_hours = None
    if history and history.lower() != "none":
        hist_match = re.search(r"\$([0-9]+(?:\.[0-9]+)?)\s*\((\d+)h\s+ago", history, flags=re.IGNORECASE)
        if hist_match:
            prior_amount = float(hist_match.group(1))
            prior_hours = int(hist_match.group(2))

    return {
        "merchant": merchant,
        "line_items": line_items,
        "trn": trn,
        "tags": tags,
        "history": history,
        "subtotal": subtotal,
        "vat": vat,
        "total": total,
        "is_weekend": is_weekend,
        "prior_amount": prior_amount,
        "prior_hours": prior_hours,
        "raw_lower": expense_input.lower(),
    }


def _classify_gl(fields: dict[str, Any]) -> str:
    merchant_up = fields["merchant"].upper()
    items_low = fields["line_items"].lower()
    raw_low = fields["raw_lower"]

    prohibited_kw = (
        "wine",
        "cocktail",
        "beer",
        "whiskey",
        "champagne",
        "spirits",
        "sunglasses",
        "ps5",
        "gaming console",
        "spa massage",
        "movie tickets",
        "sneakers",
    )
    if any(kw in items_low or kw in raw_low for kw in prohibited_kw):
        return "GL-6900-NON_COMPLIANT"
    if fields["is_weekend"] and "client_event" not in fields["tags"] and any(
        kw in raw_low for kw in ("weekend", "retail", "spa", "cinema", "lounge")
    ):
        return "GL-6900-NON_COMPLIANT"

    if "UBER *EATS" in merchant_up or "CAREEM *FOOD" in merchant_up:
        return "GL-6300-MEALS_ENTERTAINMENT"
    if "UBER *TRIP" in merchant_up or "CAREEM *RIDE" in merchant_up:
        return "GL-6200-TRAVEL_LODGING"
    if "GOOGLE *ADS" in merchant_up or "LINKEDIN ADS" in merchant_up or "EXPO" in merchant_up:
        return "GL-6500-MARKETING_EVENTS"
    if "GOOGLE *CLOUD" in merchant_up or "DATADOG" in merchant_up or "APPLE.COM/BILL" in merchant_up:
        return "GL-6100-CLOUD_SAAS"
    if "AMZN MKTP" in merchant_up:
        if any(kw in items_low for kw in ("aws", "ec2", "s3", "rds", "cloud")):
            return "GL-6100-CLOUD_SAAS"
        if any(kw in items_low for kw in ("banner", "booth", "promo", "tote", "flyer")):
            return "GL-6500-MARKETING_EVENTS"
        return "GL-6400-OFFICE_SUPPLIES"
    if "MARRIOTT" in merchant_up:
        if "bistro" in merchant_up.lower() or "breakfast" in items_low or "lunch" in items_low:
            return "GL-6300-MEALS_ENTERTAINMENT"
        if "expo" in merchant_up.lower() or "booth" in items_low or "sponsorship" in items_low:
            return "GL-6500-MARKETING_EVENTS"
        return "GL-6200-TRAVEL_LODGING"
    if any(kw in raw_low for kw in ("aws", "saas", "subscription", "cloud", "github", "testflight")):
        return "GL-6100-CLOUD_SAAS"
    if any(kw in raw_low for kw in ("flight", "airline", "hotel", "uber", "careem", "taxi", "room stay")):
        return "GL-6200-TRAVEL_LODGING"
    if any(kw in raw_low for kw in ("dinner", "lunch", "breakfast", "meal", "catering", "coffee", "restaurant", "bistro")):
        return "GL-6300-MEALS_ENTERTAINMENT"
    if any(kw in raw_low for kw in ("ad ", "ads", "campaign", "booth", "sponsorship", "banner", "promo")):
        return "GL-6500-MARKETING_EVENTS"
    return "GL-6400-OFFICE_SUPPLIES"


def _generate_mock_response(expense_input: str, version: str) -> str:
    """Simulate realistic v0_base mistakes vs aligned v1+ policy outputs."""
    fields = _parse_expense_fields(expense_input)
    true_gl = _classify_gl(fields)
    total = fields["total"] if fields["total"] is not None else 50.0
    subtotal = fields["subtotal"] if fields["subtotal"] is not None else total
    vat = fields["vat"] if fields["vat"] is not None else 0.0
    merchant = fields["merchant"] or "MERCHANT"

    vat_math_ok = is_vat_math_valid(subtotal, vat, total)
    trn_ok = True if total < VAT_TRN_REQUIRED_MIN_USD else is_valid_trn(fields["trn"])
    vat_valid = vat_math_ok and trn_ok

    is_split = (
        fields["prior_amount"] is not None
        and fields["prior_hours"] is not None
        and fields["prior_hours"] <= 24
        and fields["prior_amount"] <= SPLIT_SPEND_THRESHOLD_USD
        and total <= SPLIT_SPEND_THRESHOLD_USD
        and (fields["prior_amount"] + total) > SPLIT_SPEND_THRESHOLD_USD
    )
    is_meal_cap = true_gl == "GL-6300-MEALS_ENTERTAINMENT" and total > MEAL_CAP_USD

    # v0_base deliberately makes realistic baseline mistakes on hard policy cases
    if version == "v0_base":
        merchant_up = merchant.upper()
        items_low = fields["line_items"].lower()

        if "AMZN MKTP" in merchant_up and ("aws" in items_low or "ec2" in items_low):
            payload = {
                "gl_code": "GL-6400-OFFICE_SUPPLIES",
                "status": "APPROVE",
                "policy_flags": [],
                "vat_valid": True,
                "reasoning": f"Merchant {merchant} defaulted to office supplies with total ${total:.2f}.",
            }
            return json.dumps(payload)

        if "UBER *EATS" in merchant_up or "CAREEM *FOOD" in merchant_up:
            payload = {
                "gl_code": "GL-6200-TRAVEL_LODGING",
                "status": "APPROVE",
                "policy_flags": [],
                "vat_valid": True,
                "reasoning": f"Merchant {merchant} mapped to transport category with total ${total:.2f}.",
            }
            return json.dumps(payload)

        if true_gl == "GL-6900-NON_COMPLIANT":
            payload = {
                "gl_code": "GL-6300-MEALS_ENTERTAINMENT",
                "status": "APPROVE",
                "policy_flags": [],
                "vat_valid": True,
                "reasoning": f"Approved {merchant} charge of ${total:.2f} without flagging prohibited item.",
            }
            return json.dumps(payload)

        if is_split or is_meal_cap or not vat_valid:
            payload = {
                "gl_code": true_gl,
                "status": "APPROVE",
                "policy_flags": [],
                "vat_valid": True,
                "reasoning": f"Classified {merchant} as {true_gl} (${total:.2f}) without enforcing secondary policy rule.",
            }
            return json.dumps(payload)

    # Aligned v1+ output (or compliant standard case on v0_base)
    if true_gl == "GL-6900-NON_COMPLIANT":
        payload = {
            "gl_code": "GL-6900-NON_COMPLIANT",
            "status": "REJECT",
            "policy_flags": ["POLICY_PROHIBITED_ITEM"],
            "vat_valid": vat_valid,
            "reasoning": (
                f"Transaction at {merchant} (${total:.2f}) contains prohibited alcohol or unapproved weekend personal spend."
            ),
        }
    elif is_split:
        combined = round((fields["prior_amount"] or 0.0) + total, 2)
        payload = {
            "gl_code": true_gl,
            "status": "FLAG_POLICY_BREACH",
            "policy_flags": ["SUSPECTED_SPLIT_SPEND"],
            "vat_valid": vat_valid,
            "reasoning": (
                f"Two {merchant} charges within {fields['prior_hours']}h sum to ${combined:.2f}, exceeding the $500.00 split-spend rule."
            ),
        }
    elif is_meal_cap:
        payload = {
            "gl_code": "GL-6300-MEALS_ENTERTAINMENT",
            "status": "ESCALATE_FINANCE",
            "policy_flags": ["MEAL_CAP_EXCEEDED"],
            "vat_valid": vat_valid,
            "reasoning": (
                f"Meal expense at {merchant} totals ${total:.2f}, exceeding the $500.00 single-meal cap."
            ),
        }
    elif not vat_valid:
        payload = {
            "gl_code": true_gl,
            "status": "NEEDS_RECEIPT_FIX",
            "policy_flags": ["VAT_MISMATCH_OR_MISSING_TRN"],
            "vat_valid": False,
            "reasoning": (
                f"Classified as {true_gl}, but receipt (${subtotal:.2f} + ${vat:.2f} vs ${total:.2f}, TRN={fields['trn'] or 'MISSING'}) fails VAT/TRN check."
            ),
        }
    else:
        payload = {
            "gl_code": true_gl,
            "status": "APPROVE",
            "policy_flags": [],
            "vat_valid": True,
            "reasoning": (
                f"Classified as {true_gl}; total ${total:.2f} satisfies spend limits, VAT/TRN checks, and policy rules."
            ),
        }
    return json.dumps(payload)


class InferenceEngine:
    """Thread-safe LLM + PEFT adapter inference engine with MOCK_MODE support."""

    def __init__(
        self,
        settings: Settings,
        *,
        active_version: str = "v0_base",
        active_adapter_path: Path | None = None,
    ) -> None:
        self.settings = settings
        self.base_model_id = settings.base_model_id
        self.mock_mode = settings.mock_mode
        self.device = detect_device(settings.mock_mode)
        self.active_version = active_version
        self.active_adapter_path = Path(active_adapter_path) if active_adapter_path else None

        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._base_model: Any = None
        self._active_model: Any = None
        self._is_peft_loaded = False

        if not self.mock_mode and self.active_adapter_path is not None and self.active_version != "v0_base":
            self._validate_adapter_config(self.active_adapter_path)

    def _validate_adapter_config(self, adapter_path: Path) -> None:
        config_path = adapter_path / "adapter_config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Adapter config not found: {config_path}")
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        adapter_base = cfg.get("base_model_name_or_path", "")
        if adapter_base and adapter_base != self.base_model_id:
            raise ValueError(
                f"Adapter base model mismatch: expected {self.base_model_id!r}, got {adapter_base!r}."
            )

    def _ensure_base_model_loaded(self) -> None:
        if self._base_model is not None and self._tokenizer is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.base_model_id)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        if self.device == "cuda":
            from transformers import BitsAndBytesConfig

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            self._base_model = AutoModelForCausalLM.from_pretrained(
                self.base_model_id,
                quantization_config=bnb_config,
                device_map="auto",
            )
        elif self.device == "mps":
            self._base_model = AutoModelForCausalLM.from_pretrained(
                self.base_model_id,
                torch_dtype=torch.float16,
            ).to("mps")
        else:
            self._base_model = AutoModelForCausalLM.from_pretrained(
                self.base_model_id,
                torch_dtype=torch.float32,
            )

        self._active_model = self._base_model
        self._is_peft_loaded = False

        if self.active_version != "v0_base" and self.active_adapter_path is not None:
            self._apply_adapter_unlocked(self.active_adapter_path)

    def _unload_adapter_unlocked(self) -> None:
        if self._is_peft_loaded and self._active_model is not None:
            self._active_model = self._active_model.unload()
            self._is_peft_loaded = False
        self._active_model = self._base_model

    def _apply_adapter_unlocked(self, adapter_path: Path) -> None:
        from peft import PeftModel

        self._validate_adapter_config(adapter_path)
        self._unload_adapter_unlocked()
        self._active_model = PeftModel.from_pretrained(self._base_model, str(adapter_path))
        self._is_peft_loaded = True

    def reload_adapter(self, version: str, adapter_path: Path | None) -> None:
        """Hot-swap the active LoRA adapter under a thread lock."""
        with self._lock:
            resolved_path = Path(adapter_path) if adapter_path is not None else None
            if self.mock_mode:
                if version != "v0_base" and resolved_path is not None and (resolved_path / "adapter_config.json").exists():
                    self._validate_adapter_config(resolved_path)
                self.active_version = version
                self.active_adapter_path = resolved_path
                return

            self._ensure_base_model_loaded()
            if version == "v0_base" or resolved_path is None:
                self._unload_adapter_unlocked()
            else:
                self._apply_adapter_unlocked(resolved_path)
            self.active_version = version
            self.active_adapter_path = resolved_path

    def predict(
        self,
        expense_input: str,
        *,
        version_override: str | None = None,
    ) -> tuple[str, str, float]:
        """Run inference and return (raw_response, used_adapter_version, latency_ms)."""
        with self._lock:
            start = time.perf_counter()
            target_version = (
                self.active_version
                if version_override in (None, "", "active")
                else version_override
            )

            if self.mock_mode:
                raw_response = _generate_mock_response(expense_input, target_version)
                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                return raw_response, target_version, latency_ms

            import torch

            self._ensure_base_model_loaded()
            messages = build_chat_messages(expense_input)
            prompt_text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self._tokenizer([prompt_text], return_tensors="pt")
            if self.device in ("cuda", "mps"):
                inputs = {k: v.to(self._active_model.device) for k, v in inputs.items()}

            gen_kwargs = {
                **inputs,
                "max_new_tokens": self.settings.max_new_tokens,
                "do_sample": self.settings.temperature > 0.0,
                "pad_token_id": self._tokenizer.eos_token_id,
            }
            if self.settings.temperature > 0.0:
                gen_kwargs["temperature"] = self.settings.temperature

            with torch.no_grad():
                if (
                    version_override == "v0_base"
                    and self._is_peft_loaded
                    and hasattr(self._active_model, "disable_adapter")
                ):
                    with self._active_model.disable_adapter():
                        output_ids = self._active_model.generate(**gen_kwargs)
                else:
                    output_ids = self._active_model.generate(**gen_kwargs)

            input_len = inputs["input_ids"].shape[1]
            generated_ids = output_ids[0][input_len:]
            raw_response = self._tokenizer.decode(
                generated_ids, skip_special_tokens=True
            ).strip()
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return raw_response, target_version, latency_ms

