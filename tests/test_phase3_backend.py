"""Phase 3 tests for SQLite persistence, inference engine, and FastAPI backend."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.policy_rules import format_prompt, validate_schema


def _make_test_settings(tmp_path: Path) -> Settings:
    adapters_dir = tmp_path / "adapters"
    logs_dir = tmp_path / "logs"
    data_dir = tmp_path / "data"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        repo_root=tmp_path,
        data_dir=data_dir,
        adapters_dir=adapters_dir,
        adapter_registry_path=adapters_dir / "registry.json",
        logs_dir=logs_dir,
        db_path=logs_dir / "app.db",
        training_history_path=logs_dir / "training_history.jsonl",
        export_dpo_path=data_dir / "curated_dpo_pairs.jsonl",
        base_model_id="Qwen/Qwen2.5-1.5B-Instruct",
        mock_mode=True,
        api_host="127.0.0.1",
        api_port=8000,
        max_new_tokens=320,
        temperature=0.1,
    )


AMZN_AWS_EXPENSE = (
    "Transaction ID: TEST-001\n"
    "Date: 2026-02-10 (Tue) | City: Dubai\n"
    "Employee: EMP-104 (Engineering)\n"
    "Merchant: AMZN MKTP *AWS-BILL\n"
    "Line Items: AWS EC2 compute instances & S3 storage bucket usage\n"
    "Subtotal: $200.00 | VAT: $10.00 | Total: $210.00\n"
    "Merchant TRN: 100123456789012\n"
    "Tags: business_expense\n"
    "Recent 24h Merchant History: None"
)

SPLIT_SPEND_EXPENSE = (
    "Transaction ID: TEST-002\n"
    "Date: 2026-02-11 (Wed) | City: Riyadh\n"
    "Employee: EMP-132 (Field Sales)\n"
    "Merchant: STAPLES CORP\n"
    "Line Items: Ergonomic laptop stands and HDMI cables\n"
    "Subtotal: $280.00 | VAT: $14.00 | Total: $294.00\n"
    "Merchant TRN: 100123456789012\n"
    "Tags: business_expense\n"
    "Recent 24h Merchant History: STAPLES CORP $260.00 (8h ago)"
)


def test_startup_registers_v0_base_and_health(tmp_path: Path) -> None:
    cfg = _make_test_settings(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["adapter_version"] == "v0_base"
    assert body["device"] == "mock"
    assert body["mock_mode"] is True
    assert body["pending_count"] == 0
    assert body["curated_count"] == 0

    registry = json.loads(cfg.adapter_registry_path.read_text(encoding="utf-8"))
    assert registry["active"] == "v0_base"
    assert registry["versions"]["v0_base"]["is_active"] is True


def test_predict_mock_v0_vs_v1_difference(tmp_path: Path) -> None:
    cfg = _make_test_settings(tmp_path)
    client = TestClient(create_app(cfg))

    r_base = client.post("/predict", json={"expense_input": AMZN_AWS_EXPENSE, "adapter_version": "active"})
    assert r_base.status_code == 200
    b_data = r_base.json()
    assert b_data["schema_valid"] is True
    assert b_data["adapter_version"] == "v0_base"
    assert b_data["parsed_json"]["gl_code"] == "GL-6400-OFFICE_SUPPLIES"
    assert isinstance(b_data["latency_ms"], float)

    r_v1 = client.post("/predict", json={"expense_input": AMZN_AWS_EXPENSE, "adapter_version": "v1"})
    assert r_v1.status_code == 200
    v1_data = r_v1.json()
    assert v1_data["schema_valid"] is True
    assert v1_data["adapter_version"] == "v1"
    assert v1_data["parsed_json"]["gl_code"] == "GL-6100-CLOUD_SAAS"


def test_two_stage_feedback_curation_and_export(tmp_path: Path) -> None:
    cfg = _make_test_settings(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    pred = client.post("/predict", json={"expense_input": SPLIT_SPEND_EXPENSE}).json()
    rejected_output = pred["raw_response"]

    fb1 = client.post(
        "/feedback",
        json={
            "prompt": format_prompt(SPLIT_SPEND_EXPENSE),
            "model_response": rejected_output,
            "thumbs_up": False,
            "failure_tag": "MISSED_SPLIT_SPEND",
        },
    )
    assert fb1.status_code == 200
    id1 = fb1.json()["item"]["id"]

    fb2 = client.post(
        "/feedback",
        json={
            "prompt": format_prompt(AMZN_AWS_EXPENSE),
            "model_response": rejected_output,
            "thumbs_up": False,
            "failure_tag": "WRONG_GL",
        },
    )
    assert fb2.status_code == 200
    id2 = fb2.json()["item"]["id"]

    pending = client.get("/pending").json()
    assert pending["total"] == 2

    # Invalid JSON / markdown fences must be rejected with 400
    bad_promote = client.post(
        f"/curate/{id1}",
        json={"action": "PROMOTE", "chosen_response": "```json\n{}\n```"},
    )
    assert bad_promote.status_code == 400

    missing_chosen = client.post(f"/curate/{id1}", json={"action": "PROMOTE"})
    assert missing_chosen.status_code == 400

    valid_chosen = json.dumps(
        {
            "gl_code": "GL-6400-OFFICE_SUPPLIES",
            "status": "FLAG_POLICY_BREACH",
            "policy_flags": ["SUSPECTED_SPLIT_SPEND"],
            "vat_valid": True,
            "reasoning": "Two STAPLES CORP charges within 8h ($260.00 + $294.00 = $554.00) exceed $500.00.",
        }
    )
    assert validate_schema(valid_chosen).is_valid

    ok_promote = client.post(
        f"/curate/{id1}",
        json={"action": "PROMOTE", "chosen_response": valid_chosen},
    )
    assert ok_promote.status_code == 200
    assert ok_promote.json()["action"] == "PROMOTE"

    # Re-curating same item must return 409
    dup_promote = client.post(
        f"/curate/{id1}",
        json={"action": "PROMOTE", "chosen_response": valid_chosen},
    )
    assert dup_promote.status_code == 409

    # Unknown feedback ID returns 404
    assert client.post("/curate/9999", json={"action": "DISMISS"}).status_code == 404

    # Dismiss second item
    dismiss = client.post(f"/curate/{id2}", json={"action": "DISMISS"})
    assert dismiss.status_code == 200
    assert client.get("/pending").json()["total"] == 0

    # Export DPO JSONL
    export = client.post("/export-dpo")
    assert export.status_code == 200
    exp_body = export.json()
    assert exp_body["exported_count"] == 1
    lines = cfg.export_dpo_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    pair = json.loads(lines[0])
    assert set(pair.keys()) == {"prompt", "chosen", "rejected"}
    assert pair["chosen"] == valid_chosen
    assert pair["rejected"] == rejected_output


def test_adapter_reload_and_rollback(tmp_path: Path) -> None:
    cfg = _make_test_settings(tmp_path)
    app = create_app(cfg)

    # Create a mock v1 adapter directory on disk
    v1_dir = cfg.adapters_dir / "v1"
    v1_dir.mkdir(parents=True, exist_ok=True)
    (v1_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": cfg.base_model_id}),
        encoding="utf-8",
    )

    client = TestClient(app)

    # Unregistered missing adapter returns 404
    assert client.post("/reload-adapter", json={"version": "v99"}).status_code == 404

    # Auto-discovers v1 from disk, hot-reloads, and marks active in SQLite + registry.json
    reload_resp = client.post("/reload-adapter", json={"version": "v1"})
    assert reload_resp.status_code == 200
    assert reload_resp.json()["active_version"] == "v1"
    assert client.get("/health").json()["adapter_version"] == "v1"

    adapters_resp = client.get("/adapters").json()
    assert adapters_resp["active_version"] == "v1"
    assert len(adapters_resp["adapters"]) == 2

    registry = json.loads(cfg.adapter_registry_path.read_text(encoding="utf-8"))
    assert registry["active"] == "v1"

    # Rollback reverts back to v0_base
    rb_resp = client.post("/rollback")
    assert rb_resp.status_code == 200
    assert rb_resp.json()["previous_version"] == "v1"
    assert rb_resp.json()["active_version"] == "v0_base"
    assert client.get("/health").json()["adapter_version"] == "v0_base"

    registry_after = json.loads(cfg.adapter_registry_path.read_text(encoding="utf-8"))
    assert registry_after["active"] == "v0_base"

