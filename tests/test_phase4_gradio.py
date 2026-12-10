"""Phase 4 tests for the minimal 2-tab Gradio UI and end-to-end FastAPI integration."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import gradio as gr
import httpx

from ui import gradio_app

REPO_ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_gradio_ui_builds_and_has_no_direct_backend_imports() -> None:
    source = (REPO_ROOT / "ui" / "gradio_app.py").read_text(encoding="utf-8")
    assert "app.db" not in source
    assert "app.inference" not in source
    assert len(source.splitlines()) <= 220

    demo = gradio_app.build_ui("http://127.0.0.1:8000")
    assert isinstance(demo, gr.Blocks)


def test_gradio_handlers_end_to_end_with_mock_fastapi(tmp_path: Path) -> None:
    v1_dir = tmp_path / "adapters" / "v1"
    v1_dir.mkdir(parents=True, exist_ok=True)
    (v1_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct"}),
        encoding="utf-8",
    )

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    export_path = tmp_path / "data" / "curated_dpo_pairs.jsonl"

    env = os.environ.copy()
    env["MOCK_MODE"] = "true"
    env["ADAPTERS_DIR"] = str(tmp_path / "adapters")
    env["LOGS_DIR"] = str(tmp_path / "logs")
    env["DB_PATH"] = str(tmp_path / "logs" / "app.db")
    env["EXPORT_DPO_PATH"] = str(export_path)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.api:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(40):
            try:
                r = httpx.get(f"{base_url}/health", timeout=1.0)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError(f"FastAPI test server failed: {proc.stderr.read()}")

        # 1. Tab 1: Predict on AMZN MKTP AWS sample (v0_base misclassifies)
        sample_text = gradio_app.load_sample("Ambiguous Merchant (AMZN MKTP AWS)")
        pretty, badge, latency, raw, correction_prefill = gradio_app.run_predict(
            sample_text, api_url=base_url
        )
        assert badge == "VALID STRICT JSON"
        assert "v0_base" in latency
        assert json.loads(raw)["gl_code"] == "GL-6400-OFFICE_SUPPLIES"
        assert correction_prefill == pretty

        # 2. Tab 1: Reject & fix -> Submit to quarantine queue
        corrected_json = json.dumps(
            {
                "gl_code": "GL-6100-CLOUD_SAAS",
                "status": "APPROVE",
                "policy_flags": [],
                "vat_valid": True,
                "reasoning": "AWS EC2/S3 usage maps to GL-6100-CLOUD_SAAS.",
            }
        )
        fb_msg = gradio_app.submit_rejection(
            sample_text,
            raw,
            "WRONG_GL",
            corrected_json,
            api_url=base_url,
        )
        assert "Queued feedback #1" in fb_msg

        # 3. Tab 2: Refresh admin dashboard
        pend_rows, _, adapter_rows, cache, admin_msg = gradio_app.refresh_admin(
            api_url=base_url
        )
        assert len(pend_rows) == 1
        assert len(adapter_rows) == 1
        assert 1 in cache
        assert "1 pending" in admin_msg

        # 4. Tab 2: Load pending item
        prompt_v, rejected_v, chosen_v = gradio_app.load_pending_item(1, cache)
        assert "AMZN MKTP *AWS-BILL" in prompt_v
        assert rejected_v == raw
        assert chosen_v == corrected_json

        # 5. Tab 2: Invalid JSON rejected, then valid JSON promoted
        bad_msg = gradio_app.curate_item(1, "PROMOTE", "```json\n{}\n```", api_url=base_url)
        assert "Curation failed" in bad_msg

        ok_msg = gradio_app.curate_item(1, "PROMOTE", chosen_v, api_url=base_url)
        assert "PROMOTED successfully" in ok_msg

        # 6. Tab 2: Export curated DPO pairs and inspect JSONL
        exp_msg = gradio_app.export_dpo(api_url=base_url)
        assert "Exported 1 curated pair(s)" in exp_msg
        lines = export_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        pair = json.loads(lines[0])
        assert set(pair.keys()) == {"prompt", "chosen", "rejected"}
        assert pair["chosen"] == corrected_json
        assert pair["rejected"] == raw

        # 7. Tab 1 Header: Switch adapter to v1 & rollback to v0_base
        hdr1, msg1 = gradio_app.switch_adapter("v1", api_url=base_url)
        assert "`v1`" in hdr1 and "`v1`" in msg1

        hdr2, msg2 = gradio_app.do_rollback(api_url=base_url)
        assert "`v0_base`" in hdr2 and "`v0_base`" in msg2
    finally:
        proc.terminate()
        proc.wait(timeout=5)

