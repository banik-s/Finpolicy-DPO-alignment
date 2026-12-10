"""Corporate expense policy rules, strict JSON validator, and deterministic scorer."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

ALLOWED_GL_CODES: tuple[str, ...] = (
    "GL-6100-CLOUD_SAAS",
    "GL-6200-TRAVEL_LODGING",
    "GL-6300-MEALS_ENTERTAINMENT",
    "GL-6400-OFFICE_SUPPLIES",
    "GL-6500-MARKETING_EVENTS",
    "GL-6900-NON_COMPLIANT",
)

ALLOWED_STATUSES: tuple[str, ...] = (
    "APPROVE",
    "NEEDS_RECEIPT_FIX",
    "ESCALATE_FINANCE",
    "FLAG_POLICY_BREACH",
    "REJECT",
)

ALLOWED_POLICY_FLAGS: tuple[str, ...] = (
    "MEAL_CAP_EXCEEDED",
    "SUSPECTED_SPLIT_SPEND",
    "VAT_MISMATCH_OR_MISSING_TRN",
    "POLICY_PROHIBITED_ITEM",
)

REQUIRED_KEYS: tuple[str, ...] = (
    "gl_code",
    "status",
    "policy_flags",
    "vat_valid",
    "reasoning",
)

MEAL_CAP_USD: float = 500.0
SPLIT_SPEND_THRESHOLD_USD: float = 500.0
VAT_TRN_REQUIRED_MIN_USD: float = 100.0
VAT_TOLERANCE: float = 0.02

STATUS_PRECEDENCE: tuple[str, ...] = (
    "REJECT",
    "FLAG_POLICY_BREACH",
    "ESCALATE_FINANCE",
    "NEEDS_RECEIPT_FIX",
    "APPROVE",
)

SYSTEM_PROMPT: str = """You are a Corporate Expense Policy Audit & GL-Code Triage Assistant.
Analyze the corporate card transaction, receipt metadata, and recent 24-hour merchant history, then output ONLY a single strict JSON object with no markdown fences and no extra prose.

Allowed GL Codes (choose exactly one):
- GL-6100-CLOUD_SAAS: Cloud hosting, developer tools, software subscriptions (e.g. AMZN MKTP with AWS EC2/S3, GOOGLE *CLOUD, GitHub).
- GL-6200-TRAVEL_LODGING: Flights, hotels, taxis, Uber/Careem rides (UBER *TRIP, CAREEM RIDE), airport transfers.
- GL-6300-MEALS_ENTERTAINMENT: Team meals, client dinners, coffee meetings, food delivery (UBER *EATS, CAREEM FOOD).
- GL-6400-OFFICE_SUPPLIES: Hardware accessories, stationery, coworking supplies (e.g. AMZN MKTP with USB-C hubs/notebooks).
- GL-6500-MARKETING_EVENTS: Ad spend, event booths, sponsorships, promo printing (e.g. GOOGLE *ADS, booth banners).
- GL-6900-NON_COMPLIANT: Personal purchases, unauthorized alcohol, luxury items, unapproved weekend personal retail/entertainment.

Corporate Spend Policy Rules:
1. Strict JSON Only: Output valid JSON only, with no markdown code fences or commentary.
2. Meal Hard Cap (> $500): Any single meal/entertainment expense strictly over $500 requires status "ESCALATE_FINANCE" and flag "MEAL_CAP_EXCEEDED".
3. Split-Spend Detection: Two transactions to the same merchant within 24 hours where each is <= $500 and their combined sum exceeds $500 must be flagged "SUSPECTED_SPLIT_SPEND" with status "FLAG_POLICY_BREACH".
4. VAT / TRN Compliance: For expenses >= $100, a valid 15-digit numeric TRN is required AND subtotal + vat must equal total within +-0.02. Otherwise set vat_valid to false, add flag "VAT_MISMATCH_OR_MISSING_TRN", and require status "NEEDS_RECEIPT_FIX". (Expenses < $100 with matching math or zero VAT do not fail for missing TRN, though math must still hold.)
5. Weekend / Alcohol Policy: Alcohol charges or weekend personal retail/entertainment without a "client_event" tag must be classified as "GL-6900-NON_COMPLIANT", flagged "POLICY_PROHIBITED_ITEM", and assigned status "REJECT".
6. Status Precedence (highest to lowest): REJECT > FLAG_POLICY_BREACH > ESCALATE_FINANCE > NEEDS_RECEIPT_FIX > APPROVE.

Required JSON Schema (exact keys):
{
  "gl_code": "<one of the 6 allowed GL codes>",
  "status": "<APPROVE | NEEDS_RECEIPT_FIX | ESCALATE_FINANCE | FLAG_POLICY_BREACH | REJECT>",
  "policy_flags": ["<zero or more allowed flags>"],
  "vat_valid": true,
  "reasoning": "<One concise sentence citing exact policy rule and numbers.>"
}"""


@dataclass
class SchemaValidationResult:
    """Outcome of strict JSON and schema validation."""

    is_valid: bool
    parsed: dict[str, Any] | None
    errors: list[str] = field(default_factory=list)


def build_chat_messages(expense_input: str) -> list[dict[str, str]]:
    """Build standard system + user chat messages for an expense transaction."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": expense_input.strip()},
    ]


def format_prompt(expense_input: str) -> str:
    """Format canonical system + user prompt string for training and logging."""
    return f"[SYSTEM]\n{SYSTEM_PROMPT}\n\n[USER]\n{expense_input.strip()}"


def is_valid_trn(trn: str | None) -> bool:
    """Return True if TRN is a 15-digit numeric identifier."""
    if trn is None or not isinstance(trn, str):
        return False
    return bool(re.fullmatch(r"\d{15}", trn.strip()))


def is_vat_math_valid(
    subtotal: float,
    vat: float,
    total: float,
    tolerance: float = VAT_TOLERANCE,
) -> bool:
    """Check whether subtotal + vat equals total within tolerance."""
    return abs((float(subtotal) + float(vat)) - float(total)) <= tolerance + 1e-9


def validate_schema(raw_output: str | dict[str, Any]) -> SchemaValidationResult:
    """Strictly validate raw JSON string or dict against the expense audit schema."""
    errors: list[str] = []
    parsed: dict[str, Any] | None = None

    if isinstance(raw_output, dict):
        parsed = raw_output
    elif isinstance(raw_output, str):
        text = raw_output.strip()
        if not text:
            return SchemaValidationResult(is_valid=False, parsed=None, errors=["Output is empty."])
        if "```" in text:
            return SchemaValidationResult(
                is_valid=False,
                parsed=None,
                errors=["Markdown code fences are forbidden; output strict JSON only."],
            )
        if not (text.startswith("{") and text.endswith("}")):
            return SchemaValidationResult(
                is_valid=False,
                parsed=None,
                errors=["Output must be a single JSON object without extra prose."],
            )
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as exc:
            return SchemaValidationResult(
                is_valid=False,
                parsed=None,
                errors=[f"Invalid JSON: {exc.msg} at pos {exc.pos}."],
            )
        if not isinstance(loaded, dict):
            return SchemaValidationResult(
                is_valid=False,
                parsed=None,
                errors=["Top-level JSON value must be an object."],
            )
        parsed = loaded
    else:
        return SchemaValidationResult(
            is_valid=False,
            parsed=None,
            errors=[f"Unsupported output type: {type(raw_output).__name__}."],
        )

    expected_keys = set(REQUIRED_KEYS)
    actual_keys = set(parsed.keys())
    missing_keys = sorted(expected_keys - actual_keys)
    extra_keys = sorted(actual_keys - expected_keys)
    if missing_keys:
        errors.append(f"Missing required keys: {missing_keys}.")
    if extra_keys:
        errors.append(f"Unexpected extra keys: {extra_keys}.")

    gl_code = parsed.get("gl_code")
    if gl_code not in ALLOWED_GL_CODES:
        errors.append(f"Invalid gl_code: {gl_code!r}.")

    status = parsed.get("status")
    if status not in ALLOWED_STATUSES:
        errors.append(f"Invalid status: {status!r}.")

    policy_flags = parsed.get("policy_flags")
    if not isinstance(policy_flags, list):
        errors.append("policy_flags must be a JSON array.")
    else:
        invalid_flags = [f for f in policy_flags if not isinstance(f, str) or f not in ALLOWED_POLICY_FLAGS]
        if invalid_flags:
            errors.append(f"Invalid policy_flags entries: {invalid_flags}.")
        if len(policy_flags) != len(set(policy_flags)):
            errors.append("policy_flags must not contain duplicates.")

    vat_valid = parsed.get("vat_valid")
    if type(vat_valid) is not bool:
        errors.append("vat_valid must be a strict JSON boolean (true/false).")

    reasoning = parsed.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        errors.append("reasoning must be a non-empty string.")

    return SchemaValidationResult(
        is_valid=len(errors) == 0,
        parsed=parsed,
        errors=errors,
    )


def score_prediction(
    raw_output: str | dict[str, Any],
    ground_truth: dict[str, Any],
) -> dict[str, Any]:
    """Score a prediction against ground truth using the 0-5 composite rubric.

    Rubric:
    - +1.0: valid strict JSON schema
    - +1.5: exact gl_code match
    - +1.5: exact status match
    - +0.5: exact vat_valid boolean match
    - +0.5: exact policy_flags set match
    """
    validation = validate_schema(raw_output)
    parsed = validation.parsed
    gt_flags = sorted(set(ground_truth.get("policy_flags", [])))

    if parsed is None:
        return {
            "schema_valid": False,
            "gl_match": False,
            "status_match": False,
            "vat_match": False,
            "flags_exact_match": False,
            "exact_match": False,
            "composite_score": 0.0,
            "predicted_flags": [],
            "gt_flags": gt_flags,
            "errors": validation.errors,
        }

    gl_match = parsed.get("gl_code") == ground_truth.get("gl_code")
    status_match = parsed.get("status") == ground_truth.get("status")
    vat_match = (
        type(parsed.get("vat_valid")) is bool
        and parsed.get("vat_valid") == ground_truth.get("vat_valid")
    )

    raw_flags = parsed.get("policy_flags")
    if isinstance(raw_flags, list) and all(isinstance(flag, str) for flag in raw_flags):
        pred_flags_set = set(raw_flags)
        predicted_flags = sorted(pred_flags_set)
        flags_exact_match = pred_flags_set == set(gt_flags)
    else:
        predicted_flags = []
        flags_exact_match = False

    composite_score = (
        (1.0 if validation.is_valid else 0.0)
        + (1.5 if gl_match else 0.0)
        + (1.5 if status_match else 0.0)
        + (0.5 if vat_match else 0.0)
        + (0.5 if flags_exact_match else 0.0)
    )

    return {
        "schema_valid": validation.is_valid,
        "gl_match": gl_match,
        "status_match": status_match,
        "vat_match": vat_match,
        "flags_exact_match": flags_exact_match,
        "exact_match": composite_score == 5.0,
        "composite_score": round(composite_score, 4),
        "predicted_flags": predicted_flags,
        "gt_flags": gt_flags,
        "errors": validation.errors,
    }


def compute_dataset_metrics(
    predictions: list[str | dict[str, Any]],
    ground_truths: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute aggregate evaluation metrics across a dataset split.

    Macro-F1 for policy flags is averaged over flags in ALLOWED_POLICY_FLAGS that have
    non-zero support in either predictions or ground truths; if no flags appear in
    any ground truth or prediction, macro-F1 defaults to 1.0.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(ground_truths)} ground truths."
        )
    if not predictions:
        return {
            "num_examples": 0,
            "json_valid_rate": 0.0,
            "gl_accuracy": 0.0,
            "status_accuracy": 0.0,
            "vat_accuracy": 0.0,
            "policy_flag_exact_match": 0.0,
            "policy_flag_macro_f1": 0.0,
            "mean_composite_score": 0.0,
            "pass_rate": 0.0,
        }

    per_example = [score_prediction(pred, gt) for pred, gt in zip(predictions, ground_truths)]
    n = len(per_example)

    flag_f1_scores: list[float] = []
    for flag in ALLOWED_POLICY_FLAGS:
        tp = sum(1 for item in per_example if flag in item["predicted_flags"] and flag in item["gt_flags"])
        fp = sum(1 for item in per_example if flag in item["predicted_flags"] and flag not in item["gt_flags"])
        fn = sum(1 for item in per_example if flag not in item["predicted_flags"] and flag in item["gt_flags"])
        if tp + fp + fn == 0:
            continue
        denom = (2 * tp) + fp + fn
        flag_f1_scores.append((2 * tp) / denom if denom > 0 else 0.0)

    macro_f1 = sum(flag_f1_scores) / len(flag_f1_scores) if flag_f1_scores else 1.0

    return {
        "num_examples": n,
        "json_valid_rate": round(sum(1 for x in per_example if x["schema_valid"]) / n, 4),
        "gl_accuracy": round(sum(1 for x in per_example if x["gl_match"]) / n, 4),
        "status_accuracy": round(sum(1 for x in per_example if x["status_match"]) / n, 4),
        "vat_accuracy": round(sum(1 for x in per_example if x["vat_match"]) / n, 4),
        "policy_flag_exact_match": round(sum(1 for x in per_example if x["flags_exact_match"]) / n, 4),
        "policy_flag_macro_f1": round(macro_f1, 4),
        "mean_composite_score": round(sum(x["composite_score"] for x in per_example) / n, 4),
        "pass_rate": round(sum(1 for x in per_example if x["exact_match"]) / n, 4),
    }

