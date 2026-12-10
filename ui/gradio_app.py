"""Minimal 2-tab Gradio UI communicating exclusively with the FastAPI backend."""

from __future__ import annotations

import json
import os
from typing import Any

import gradio as gr
import requests

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
FAILURE_TAGS = ["WRONG_GL", "BAD_JSON", "MISSED_SPLIT_SPEND", "VAT_MATH_ERROR", "MISSED_POLICY_BREACH"]
SAMPLE_EXPENSES: dict[str, str] = {
    "Ambiguous Merchant (AMZN MKTP AWS)": (
        "Transaction ID: DEMO-001\nDate: 2026-02-10 (Tue) | City: Dubai\nEmployee: EMP-104 (Engineering)\n"
        "Merchant: AMZN MKTP *AWS-BILL\nLine Items: AWS EC2 compute instances & S3 storage bucket usage\n"
        "Subtotal: $200.00 | VAT: $10.00 | Total: $210.00\nMerchant TRN: 100123456789012\nTags: business_expense\nRecent 24h Merchant History: None"
    ),
    "Ambiguous Merchant (UBER *EATS)": (
        "Transaction ID: DEMO-002\nDate: 2026-02-11 (Wed) | City: Dubai\nEmployee: EMP-118 (Platform Infra)\n"
        "Merchant: UBER *EATS\nLine Items: Late-night engineering deployment team dinner delivery\n"
        "Subtotal: $120.00 | VAT: $6.00 | Total: $126.00\nMerchant TRN: 100456789012345\nTags: business_expense\nRecent 24h Merchant History: None"
    ),
    "Split-Spend Breach (STAPLES CORP)": (
        "Transaction ID: DEMO-003\nDate: 2026-02-12 (Thu) | City: Riyadh\nEmployee: EMP-132 (Field Sales)\n"
        "Merchant: STAPLES CORP\nLine Items: Ergonomic laptop stands and HDMI cables\n"
        "Subtotal: $280.00 | VAT: $14.00 | Total: $294.00\nMerchant TRN: 100987654321098\nTags: business_expense\nRecent 24h Merchant History: STAPLES CORP $260.00 (8h ago)"
    ),
    "VAT/TRN Mismatch (DATADOG INC)": (
        "Transaction ID: DEMO-004\nDate: 2026-02-16 (Mon) | City: London\nEmployee: EMP-179 (Finance Ops)\n"
        "Merchant: DATADOG INC\nLine Items: APM Pro hosts & log ingestion monthly subscription\n"
        "Subtotal: $220.00 | VAT: $11.00 | Total: $249.50\nMerchant TRN: MISSING\nTags: business_expense\nRecent 24h Merchant History: None"
    ),
    "Meal Cap Exceeded (NOBU RESTAURANT)": (
        "Transaction ID: DEMO-005\nDate: 2026-02-18 (Wed) | City: Singapore\nEmployee: EMP-228 (AI Research)\n"
        "Merchant: NOBU RESTAURANT\nLine Items: Executive client dinner (6 pax, food & non-alcoholic beverages)\n"
        "Subtotal: $610.00 | VAT: $30.50 | Total: $640.50\nMerchant TRN: 100334455667788\nTags: business_expense\nRecent 24h Merchant History: None"
    ),
}


def _err_msg(resp: requests.Response) -> str:
    try:
        detail = resp.json().get("detail", resp.text)
    except Exception:
        detail = resp.text
    return f"HTTP {resp.status_code}: {detail}"


def load_sample(sample_name: str) -> str:
    return SAMPLE_EXPENSES.get(sample_name, "")


def switch_adapter(version: str, api_url: str = API_BASE_URL) -> tuple[str, str]:
    if not version:
        return "**Active Adapter:** unknown", "Select an adapter version first."
    resp = requests.post(f"{api_url}/reload-adapter", json={"version": version}, timeout=30)
    if not resp.ok:
        return "**Switch failed**", _err_msg(resp)
    active = resp.json()["active_version"]
    return f"**Active Adapter:** `{active}`", f"Switched active adapter to `{active}`."


def do_rollback(api_url: str = API_BASE_URL) -> tuple[str, str]:
    resp = requests.post(f"{api_url}/rollback", timeout=30)
    if not resp.ok:
        return "**Rollback failed**", _err_msg(resp)
    body = resp.json()
    active = body["active_version"]
    return f"**Active Adapter:** `{active}`", f"Rolled back `{body['previous_version']}` -> `{active}`."


def run_predict(expense_input: str, api_url: str = API_BASE_URL) -> tuple[str, str, str, str, str]:
    if not expense_input.strip():
        return "", "INVALID: Empty input", "0.0 ms", "", ""
    resp = requests.post(f"{api_url}/predict", json={"expense_input": expense_input, "adapter_version": "active"}, timeout=60)
    if not resp.ok:
        return "", f"ERROR: {_err_msg(resp)}", "0.0 ms", "", ""
    data = resp.json()
    raw = data["raw_response"]
    pretty = json.dumps(data["parsed_json"], indent=2) if data.get("parsed_json") else raw
    badge = "VALID STRICT JSON" if data["schema_valid"] else f"INVALID: {'; '.join(data['validation_errors'])}"
    latency = f"{data['latency_ms']:.2f} ms ({data['adapter_version']})"
    return pretty, badge, latency, raw, pretty


def submit_approval(expense_input: str, raw_response: str, api_url: str = API_BASE_URL) -> str:
    if not raw_response.strip():
        return "Run an audit prediction before submitting feedback."
    resp = requests.post(f"{api_url}/feedback", json={"prompt": expense_input, "model_response": raw_response, "thumbs_up": True}, timeout=10)
    return f"Logged positive feedback #{resp.json()['item']['id']}." if resp.ok else _err_msg(resp)


def submit_rejection(expense_input: str, raw_response: str, failure_tag: str, suggested_correction: str, api_url: str = API_BASE_URL) -> str:
    if not raw_response.strip():
        return "Run an audit prediction before submitting feedback."
    resp = requests.post(
        f"{api_url}/feedback",
        json={"prompt": expense_input, "model_response": raw_response, "thumbs_up": False, "failure_tag": failure_tag, "suggested_correction": suggested_correction.strip() or None},
        timeout=10,
    )
    return f"Queued feedback #{resp.json()['item']['id']} for admin review." if resp.ok else _err_msg(resp)


def refresh_tables(api_url: str = API_BASE_URL) -> tuple[list[list[Any]], Any, list[list[Any]], dict[int, dict[str, Any]]]:
    pend_resp = requests.get(f"{api_url}/pending", timeout=10)
    adp_resp = requests.get(f"{api_url}/adapters", timeout=10)
    if not pend_resp.ok or not adp_resp.ok:
        return [], gr.update(choices=[], value=None), [], {}
    pending_items = pend_resp.json().get("items", [])
    adapters = adp_resp.json().get("adapters", [])
    pending_rows = [[r["id"], r["created_at"], r["adapter_version"], bool(r["thumbs_up"]), r.get("failure_tag") or "", r["review_status"]] for r in pending_items]
    adapter_rows = [[a["version"], a["num_train_pairs"], a["eval_win_rate"], a["eval_json_valid_rate"], a["eval_gl_accuracy"], a["eval_policy_f1"], bool(a["promoted"]), bool(a["is_active"])] for a in adapters]
    cache = {int(r["id"]): r for r in pending_items}
    ids = [int(r["id"]) for r in pending_items]
    return pending_rows, gr.update(choices=ids, value=ids[0] if ids else None), adapter_rows, cache


def refresh_admin(api_url: str = API_BASE_URL) -> tuple[list[list[Any]], Any, list[list[Any]], dict[int, dict[str, Any]], str]:
    pending_rows, dd_update, adapter_rows, cache = refresh_tables(api_url)
    return pending_rows, dd_update, adapter_rows, cache, f"Loaded {len(cache)} pending item(s)."


def load_pending_item(feedback_id: int | str | None, cache: dict[int, dict[str, Any]]) -> tuple[str, str, str]:
    item = cache.get(int(feedback_id)) if feedback_id is not None and cache else None
    if not item:
        return "", "", ""
    return item["prompt"], item["model_response"], item.get("suggested_correction") or item["model_response"]


def curate_item(feedback_id: int | str | None, action: str, chosen_response: str, api_url: str = API_BASE_URL) -> str:
    if feedback_id is None:
        return "Select a pending feedback ID first."
    payload: dict[str, Any] = {"action": action}
    if action == "PROMOTE":
        payload["chosen_response"] = chosen_response
    resp = requests.post(f"{api_url}/curate/{int(feedback_id)}", json=payload, timeout=10)
    return f"Feedback #{feedback_id} {action}D successfully." if resp.ok else f"Curation failed — {_err_msg(resp)}"


def export_dpo(api_url: str = API_BASE_URL) -> str:
    resp = requests.post(f"{api_url}/export-dpo", timeout=15)
    if not resp.ok:
        return _err_msg(resp)
    body = resp.json()
    return f"Exported {body['exported_count']} curated pair(s) to {body['file_path']}"


def build_ui(api_url: str = API_BASE_URL) -> gr.Blocks:
    first_sample = next(iter(SAMPLE_EXPENSES))
    with gr.Blocks(title="Expense Policy Audit & DPO Alignment") as demo:
        gr.Markdown("## Corporate Expense Policy & GL-Code Triage Agent (HITL DPO)")
        raw_state, pending_cache_state = gr.State(""), gr.State({})
        with gr.Tab("1. Expense Audit & Live Feedback"):
            with gr.Row():
                adapter_badge = gr.Markdown("**Active Adapter:** `v0_base`")
                adapter_dd = gr.Dropdown(choices=["v0_base", "v1"], value="v0_base", label="Adapter Version")
                switch_btn, rollback_btn = gr.Button("Switch Adapter"), gr.Button("Rollback")
            header_status = gr.Textbox(label="Adapter Status", interactive=False)
            with gr.Row():
                with gr.Column():
                    sample_dd = gr.Dropdown(choices=list(SAMPLE_EXPENSES.keys()), value=first_sample, label="Sample Messy Expenses")
                    expense_box = gr.Textbox(value=SAMPLE_EXPENSES[first_sample], lines=9, label="Expense / Receipt Metadata")
                    predict_btn = gr.Button("Run Audit", variant="primary")
                with gr.Column():
                    output_json = gr.Textbox(lines=9, label="Model JSON Output", interactive=False)
                    with gr.Row():
                        schema_badge = gr.Textbox(label="Schema Check", interactive=False)
                        latency_box = gr.Textbox(label="Latency", interactive=False)
            with gr.Row():
                approve_btn = gr.Button("👍 Approve")
                failure_tag_dd = gr.Dropdown(choices=FAILURE_TAGS, value="WRONG_GL", label="Failure Tag")
            correction_box = gr.Textbox(lines=6, label="Reject & Fix JSON (pre-filled from model output)")
            with gr.Row():
                reject_btn = gr.Button("👎 Submit to Quarantine Queue")
                fb_status = gr.Textbox(label="Feedback Status", interactive=False)
        with gr.Tab("2. Admin Curation, Export & Eval Dashboard"):
            refresh_btn = gr.Button("Refresh Dashboard", variant="primary")
            pending_table = gr.Dataframe(headers=["id", "created_at", "adapter_version", "thumbs_up", "failure_tag", "review_status"], label="Stage 1: Pending Feedback Quarantine", interactive=False)
            with gr.Row():
                fb_id_dd = gr.Dropdown(choices=[], label="Select Pending Feedback ID")
                promote_btn, dismiss_btn = gr.Button("Validate & Promote to DPO Dataset", variant="primary"), gr.Button("Dismiss")
            with gr.Row():
                prompt_view = gr.Textbox(lines=6, label="Prompt / Transaction", interactive=False)
                rejected_view = gr.Textbox(lines=6, label="Rejected Model Output", interactive=False)
                chosen_edit = gr.Textbox(lines=6, label="Chosen JSON (must pass strict schema)")
            admin_status = gr.Textbox(label="Moderation & Export Status", interactive=False)
            export_btn = gr.Button("Export Curated Pairs to JSONL")
            adapters_table = gr.Dataframe(headers=["version", "num_train_pairs", "eval_win_rate", "eval_json_valid_rate", "eval_gl_accuracy", "eval_policy_f1", "promoted", "is_active"], label="Adapter Registry & Eval Gate Metrics", interactive=False)

        sample_dd.change(load_sample, inputs=[sample_dd], outputs=[expense_box])
        switch_btn.click(lambda v: switch_adapter(v, api_url), inputs=[adapter_dd], outputs=[adapter_badge, header_status])
        rollback_btn.click(lambda: do_rollback(api_url), outputs=[adapter_badge, header_status])
        predict_btn.click(lambda x: run_predict(x, api_url), inputs=[expense_box], outputs=[output_json, schema_badge, latency_box, raw_state, correction_box])
        approve_btn.click(lambda x, r: submit_approval(x, r, api_url), inputs=[expense_box, raw_state], outputs=[fb_status])
        reject_btn.click(lambda x, r, t, c: submit_rejection(x, r, t, c, api_url), inputs=[expense_box, raw_state, failure_tag_dd, correction_box], outputs=[fb_status])
        refresh_btn.click(lambda: refresh_admin(api_url), outputs=[pending_table, fb_id_dd, adapters_table, pending_cache_state, admin_status])
        fb_id_dd.change(load_pending_item, inputs=[fb_id_dd, pending_cache_state], outputs=[prompt_view, rejected_view, chosen_edit])
        promote_btn.click(lambda fid, ch: curate_item(fid, "PROMOTE", ch, api_url), inputs=[fb_id_dd, chosen_edit], outputs=[admin_status]).then(lambda: refresh_tables(api_url), outputs=[pending_table, fb_id_dd, adapters_table, pending_cache_state])
        dismiss_btn.click(lambda fid: curate_item(fid, "DISMISS", "", api_url), inputs=[fb_id_dd], outputs=[admin_status]).then(lambda: refresh_tables(api_url), outputs=[pending_table, fb_id_dd, adapters_table, pending_cache_state])
        export_btn.click(lambda: export_dpo(api_url), outputs=[admin_status])
    return demo


if __name__ == "__main__":
    build_ui().launch(server_name=os.getenv("GRADIO_HOST", "127.0.0.1"), server_port=int(os.getenv("GRADIO_PORT", "7860")))
