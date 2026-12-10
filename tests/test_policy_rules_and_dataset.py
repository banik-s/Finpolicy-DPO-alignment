"""Phase 2 tests for policy rules, strict JSON validation, scoring, and synthetic datasets."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from app.policy_rules import (
    ALLOWED_GL_CODES,
    ALLOWED_POLICY_FLAGS,
    ALLOWED_STATUSES,
    compute_dataset_metrics,
    is_valid_trn,
    is_vat_math_valid,
    score_prediction,
    validate_schema,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def _sample_valid_payload() -> dict:
    return {
        "gl_code": "GL-6100-CLOUD_SAAS",
        "status": "APPROVE",
        "policy_flags": [],
        "vat_valid": True,
        "reasoning": "AWS EC2 usage maps to GL-6100-CLOUD_SAAS and passes all checks.",
    }


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_validate_schema_accepts_valid_dict_and_json_str() -> None:
    payload = _sample_valid_payload()
    assert validate_schema(payload).is_valid
    res = validate_schema(json.dumps(payload))
    assert res.is_valid
    assert res.parsed == payload
    assert res.errors == []


def test_validate_schema_rejects_fences_prose_and_malformed_json() -> None:
    payload_str = json.dumps(_sample_valid_payload())
    assert not validate_schema(f"```json\n{payload_str}\n```").is_valid
    assert not validate_schema(f"Here is the JSON:\n{payload_str}").is_valid
    assert not validate_schema("{bad json").is_valid
    assert not validate_schema("").is_valid
    assert not validate_schema("[1, 2, 3]").is_valid


def test_validate_schema_rejects_bad_keys_types_and_enums() -> None:
    base = _sample_valid_payload()

    missing = dict(base)
    del missing["reasoning"]
    assert not validate_schema(missing).is_valid

    extra = dict(base)
    extra["extra_field"] = 123
    assert not validate_schema(extra).is_valid

    bad_gl = dict(base)
    bad_gl["gl_code"] = "GL-9999-UNKNOWN"
    assert not validate_schema(bad_gl).is_valid

    bad_status = dict(base)
    bad_status["status"] = "MAYBE"
    assert not validate_schema(bad_status).is_valid

    bad_flag = dict(base)
    bad_flag["policy_flags"] = ["MADE_UP_FLAG"]
    assert not validate_schema(bad_flag).is_valid

    dup_flag = dict(base)
    dup_flag["policy_flags"] = ["MEAL_CAP_EXCEEDED", "MEAL_CAP_EXCEEDED"]
    assert not validate_schema(dup_flag).is_valid

    int_vat = dict(base)
    int_vat["vat_valid"] = 1
    assert not validate_schema(int_vat).is_valid

    str_vat = dict(base)
    str_vat["vat_valid"] = "true"
    assert not validate_schema(str_vat).is_valid

    empty_reason = dict(base)
    empty_reason["reasoning"] = "   "
    assert not validate_schema(empty_reason).is_valid


def test_trn_and_vat_math_helpers() -> None:
    assert is_valid_trn("100123456789012")
    assert not is_valid_trn("12345")
    assert not is_valid_trn("10012345678901A")
    assert not is_valid_trn(None)

    assert is_vat_math_valid(100.0, 5.0, 105.0)
    assert is_vat_math_valid(100.0, 5.0, 105.02)
    assert not is_vat_math_valid(100.0, 5.0, 105.05)


def test_score_prediction_and_metrics() -> None:
    gt = {
        "gl_code": "GL-6300-MEALS_ENTERTAINMENT",
        "status": "ESCALATE_FINANCE",
        "policy_flags": ["MEAL_CAP_EXCEEDED"],
        "vat_valid": True,
        "reasoning": "Meal exceeds $500 cap.",
    }
    perfect = score_prediction(json.dumps(gt), gt)
    assert perfect["composite_score"] == 5.0
    assert perfect["exact_match"] is True

    wrong_gl = dict(gt)
    wrong_gl["gl_code"] = "GL-6400-OFFICE_SUPPLIES"
    partial = score_prediction(json.dumps(wrong_gl), gt)
    assert partial["composite_score"] == 3.5
    assert partial["gl_match"] is False
    assert partial["status_match"] is True

    malformed = score_prediction("```json\n{}\n```", gt)
    assert malformed["composite_score"] == 0.0
    assert malformed["schema_valid"] is False

    metrics = compute_dataset_metrics([json.dumps(gt), json.dumps(wrong_gl)], [gt, gt])
    assert metrics["num_examples"] == 2
    assert metrics["json_valid_rate"] == 1.0
    assert metrics["gl_accuracy"] == 0.5
    assert metrics["mean_composite_score"] == 4.25
    assert metrics["pass_rate"] == 0.5


def test_generated_datasets_exist_with_exact_counts_and_no_overlap() -> None:
    train = _load_jsonl(DATA_DIR / "seed_train_pool.jsonl")
    eval_fail = _load_jsonl(DATA_DIR / "eval_failure_set.jsonl")
    eval_reg = _load_jsonl(DATA_DIR / "eval_regression_set.jsonl")

    assert len(train) == 140
    assert len(eval_fail) == 40
    assert len(eval_reg) == 20

    all_records = train + eval_fail + eval_reg
    assert len(all_records) == 200

    ids = [r["id"] for r in all_records]
    prompts = [r["prompt"] for r in all_records]
    bodies = [r["expense_input"].split("\n", 1)[1] for r in all_records]

    assert len(set(ids)) == 200
    assert len(set(prompts)) == 200
    assert len(set(bodies)) == 200


def test_all_200_ground_truths_pass_validator_and_100_percent_score() -> None:
    all_records = (
        _load_jsonl(DATA_DIR / "seed_train_pool.jsonl")
        + _load_jsonl(DATA_DIR / "eval_failure_set.jsonl")
        + _load_jsonl(DATA_DIR / "eval_regression_set.jsonl")
    )

    preds = []
    gts = []
    for rec in all_records:
        gt = rec["ground_truth"]
        assert validate_schema(gt).is_valid, f"Dict failed for {rec['id']}"
        gt_str = json.dumps(gt)
        assert validate_schema(gt_str).is_valid, f"JSON str failed for {rec['id']}"
        assert gt["gl_code"] in ALLOWED_GL_CODES
        assert gt["status"] in ALLOWED_STATUSES
        assert all(f in ALLOWED_POLICY_FLAGS for f in gt["policy_flags"])

        cat = rec["category"]
        if cat in ("standard", "ambiguous_merchant"):
            assert gt["status"] == "APPROVE"
            assert gt["policy_flags"] == []
            assert gt["vat_valid"] is True
        elif cat == "vat_math_error":
            assert gt["status"] == "NEEDS_RECEIPT_FIX"
            assert gt["policy_flags"] == ["VAT_MISMATCH_OR_MISSING_TRN"]
            assert gt["vat_valid"] is False
        elif cat == "split_spend":
            assert gt["status"] == "FLAG_POLICY_BREACH"
            assert gt["policy_flags"] == ["SUSPECTED_SPLIT_SPEND"]
            assert gt["vat_valid"] is True
        elif cat == "meal_cap":
            assert gt["gl_code"] == "GL-6300-MEALS_ENTERTAINMENT"
            assert gt["status"] == "ESCALATE_FINANCE"
            assert gt["policy_flags"] == ["MEAL_CAP_EXCEEDED"]
            assert gt["vat_valid"] is True
        elif cat == "policy_breach":
            assert gt["gl_code"] == "GL-6900-NON_COMPLIANT"
            assert gt["status"] == "REJECT"
            assert gt["policy_flags"] == ["POLICY_PROHIBITED_ITEM"]
            assert gt["vat_valid"] is True

        preds.append(gt_str)
        gts.append(gt)

    metrics = compute_dataset_metrics(preds, gts)
    assert metrics["num_examples"] == 200
    assert metrics["json_valid_rate"] == 1.0
    assert metrics["gl_accuracy"] == 1.0
    assert metrics["status_accuracy"] == 1.0
    assert metrics["vat_accuracy"] == 1.0
    assert metrics["policy_flag_exact_match"] == 1.0
    assert metrics["policy_flag_macro_f1"] == 1.0
    assert metrics["mean_composite_score"] == 5.0
    assert metrics["pass_rate"] == 1.0


def test_dataset_generation_is_deterministic() -> None:
    files = [
        DATA_DIR / "seed_train_pool.jsonl",
        DATA_DIR / "eval_failure_set.jsonl",
        DATA_DIR / "eval_regression_set.jsonl",
    ]
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "generate_dataset.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Total generated records: 200" in proc.stdout

    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert before == after

