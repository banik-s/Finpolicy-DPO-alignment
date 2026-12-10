# Self-Improving Expense Policy & GL-Categorization Agent (HITL DPO)

A production-oriented **Human-in-the-Loop (HITL) Direct Preference Optimization (DPO)** system for corporate expense policy auditing and General Ledger (GL) code triage.  
It separates **FastAPI** model serving from a **Gradio** review interface, enforces **two-stage SQLite feedback curation** so noisy clicks never poison training data, trains **batched 4-bit QLoRA DPO** adapters on a free **Google Colab T4 (15GB VRAM)** GPU, and gates adapter promotion with an **automated held-out evaluation benchmark** before hot-reloading or rolling back weights.

---

## System Architecture

```mermaid
flowchart TD
    UI["Gradio 2-Tab UI (ui/gradio_app.py)"] -->|"HTTP JSON"| API["FastAPI Backend (app/api.py)"]
    API -->|"Thread-safe lock"| INF["InferenceEngine (app/inference.py)"]
    INF -->|"Load / Unload LoRA"| REG["Versioned LoRA Registry (adapters/v0_base, v1...)"]

    UI -->|"Thumbs Down + Suggested Fix"| S1["SQLite Stage 1: pending_feedback"]
    S1 -->|"Admin Review + validate_schema()"| GATE_HUMAN{"Schema Valid?"}
    GATE_HUMAN -->|"400 Rejected"| S1
    GATE_HUMAN -->|"Promoted"| S2["SQLite Stage 2: curated_dpo_pairs"]

    S2 -->|"POST /export-dpo"| JSONL["TRL Preference Dataset (data/curated_dpo_pairs.jsonl)"]
    POOL["Baseline Failure Mining (scripts/collect_baseline_failures.py)"] -->|"seed_train_pool.jsonl errors"| JSONL

    JSONL -->|"Colab Free T4 (fp16=True, ref_model=None)"| TRAIN["Batched 4-bit QLoRA DPO (training/train_dpo.py)"]
    TRAIN -->|"Candidate LoRA + training_history.jsonl"| EVAL["Automated Eval Gate (eval/eval_gate.py)"]

    EVAL -->|"Net Win-Rate >= +15% & Regression <= 2%"| VERDICT{"Promotion Gate"}
    VERDICT -->|"PROMOTE"| REG
    VERDICT -->|"BLOCK"| ROLLBACK["Keep Previous / Instant Rollback"]
```

---

## Key Engineering Features

1. **Two-Stage HITL Feedback Moderation (`app/db.py`, `app/api.py`):**
   - Stage 1 (`pending_feedback`) quarantines raw user thumbs-up/down reports and suggested fixes.
   - Stage 2 (`curated_dpo_pairs`) accepts a pair **only** after an admin promotes it AND `policy_rules.validate_schema()` confirms the `chosen` JSON strictly conforms to the 5-key policy schema with zero markdown fences or invalid enums.
2. **Versioned Adapter Registry with Hot-Reload & Instant Rollback (`app/inference.py`, `adapters/registry.json`):**
   - Keeps a clean base model reference guarded by `threading.Lock()`.
   - Verifies `adapter_config.json` base model compatibility, unloads any active `PeftModel` via `.unload()`, and hot-swaps adapters in memory without restarting FastAPI.
3. **Batched 4-bit QLoRA DPO for Colab T4 (`training/train_dpo.py`):**
   - Uses `nf4` quantization (`bnb_4bit_compute_dtype=torch.float16`), `fp16=True` / `bf16=False` (Turing T4 compatible), `gradient_checkpointing=True`, `optim="paged_adamw_8bit"`, and `ref_model=None` so TRL reuses the frozen base weights without loading a second copy into VRAM.
   - Logs step-level `loss`, `rewards/chosen`, `rewards/rejected`, `rewards/margins`, and `rewards/accuracies` to `logs/training_history.jsonl`.
4. **Automated Pre-Promotion Evaluation Gate (`eval/eval_gate.py`):**
   - Evaluates `v0_base` vs candidate `v{N}` on two leak-free held-out splits (`data/eval_failure_set.jsonl` and `data/eval_regression_set.jsonl`).
   - Blocks promotion unless:
     - `candidate_mean_composite_score > baseline_mean_composite_score`, **and**
     - `win_rate >= loss_rate + 0.15` (+15% net win-rate uplift on held-out failure cases), **and**
     - `candidate_regression_pass_rate >= baseline_regression_pass_rate - 0.02` (no catastrophic forgetting on standard approvals).

---

## Engineering Trade-Offs

| Decision | Chosen Approach | Why It Fits Better Than the Alternative |
| :--- | :--- | :--- |
| **Feedback & Registry Persistence** | **SQLite** (`logs/app.db`) | Zero external broker ops (no Docker/Kafka cluster) for single-node HITL review, transactional `PENDING -> PROMOTED` guarantees, foreign-key auditability, and trivial backup. |
| **Preference Optimization Regime** | **Batched Offline 4-bit QLoRA DPO** (`effective_batch_size=8`) | Single-sample online updates cause high gradient variance, catastrophic forgetting, and unstable reward margins. Offline batched DPO stabilizes gradients and fits inside a free 15GB Colab T4. |
| **Adapter Release Gate** | **Deterministic 0–5 Rubric + Held-Out Regression Set** | Prevents noisy fixes or reward hacking from silently degrading previously passing expense categories; zero API judge cost and 100% reproducible. |
| **Serving vs UI Coupling** | **FastAPI + Gradio + `MOCK_MODE=true`** | Clean HTTP boundary lets the inference service scale independently and enables full end-to-end API, DB, and UI smoke testing on a CPU laptop in seconds. |

---

## Domain Task, Rules & Dataset Splits

The assistant receives corporate card transaction metadata, receipt line items, VAT/TRN fields, and 24-hour merchant history, and must output **strict JSON only**:

```json
{
  "gl_code": "GL-6100-CLOUD_SAAS",
  "status": "APPROVE",
  "policy_flags": [],
  "vat_valid": true,
  "reasoning": "Line items (AWS EC2 compute instances) map to GL-6100-CLOUD_SAAS and all VAT/spend checks pass."
}
```

- **Allowed GL Codes:** `GL-6100-CLOUD_SAAS`, `GL-6200-TRAVEL_LODGING`, `GL-6300-MEALS_ENTERTAINMENT`, `GL-6400-OFFICE_SUPPLIES`, `GL-6500-MARKETING_EVENTS`, `GL-6900-NON_COMPLIANT`.
- **Policy Rules & Precedence (`REJECT > FLAG_POLICY_BREACH > ESCALATE_FINANCE > NEEDS_RECEIPT_FIX > APPROVE`):**
  1. **Strict JSON Only** (no markdown fences or extra prose).
  2. **Meal Cap (`> $500`):** `ESCALATE_FINANCE` + `MEAL_CAP_EXCEEDED`.
  3. **Split-Spend Detection:** Same merchant within 24h, each `<= $500` with sum `> $500` -> `FLAG_POLICY_BREACH` + `SUSPECTED_SPLIT_SPEND`.
  4. **VAT / TRN Compliance:** Expenses `>= $100` require a 15-digit numeric TRN and `subtotal + vat == total` (`±0.02`) -> `NEEDS_RECEIPT_FIX` + `VAT_MISMATCH_OR_MISSING_TRN`.
  5. **Alcohol / Weekend Personal Spend:** Without `"client_event"` tag -> `GL-6900-NON_COMPLIANT`, `REJECT`, `POLICY_PROHIBITED_ITEM`.
  6. **Merchant Disambiguation:** Hard negatives (`AMZN MKTP` AWS vs office supplies vs promo print; `UBER *TRIP` vs `UBER *EATS`; `CAREEM *RIDE` vs `CAREEM *FOOD`; `GOOGLE *CLOUD` vs `GOOGLE *ADS`).

| Dataset Split | Count | Purpose |
| :--- | :---: | :--- |
| `data/seed_train_pool.jsonl` | 140 | Diverse edge-case pool for baseline failure mining (`v0_base` -> `curated_dpo_pairs.jsonl`) |
| `data/eval_failure_set.jsonl` | 40 | Held-out tricky policy & merchant disambiguation cases (never touched in training) |
| `data/eval_regression_set.jsonl` | 20 | Held-out standard approvals & negative-control traps to detect forgetting |

---

## Local Quickstart (Zero-GPU `MOCK_MODE=true`)

### 1. Install Local Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the FastAPI Backend
**Windows PowerShell:**
```powershell
$env:MOCK_MODE="true"
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

**Linux / macOS:**
```bash
MOCK_MODE=true python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

### 3. Launch the Gradio UI (in a second terminal)
```bash
python ui/gradio_app.py
```
Open `http://127.0.0.1:7860` to audit sample expenses, submit corrections to the quarantine queue, validate/promote pairs in Tab 2, export `data/curated_dpo_pairs.jsonl`, and hot-swap or roll back adapters.

### 4. Run Automated Tests
```bash
python -m pytest -v
```

### FastAPI Endpoints
| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Active adapter version, device, and pending/curated counts |
| `POST` | `/predict` | Run expense audit + strict schema validation + latency |
| `POST` | `/feedback` | Log thumbs-up/down + optional fix into `pending_feedback` |
| `GET` | `/pending` | List all `PENDING` moderation items |
| `POST` | `/curate/{feedback_id}` | `PROMOTE` (schema-gated) into `curated_dpo_pairs` or `DISMISS` |
| `POST` | `/export-dpo` | Export curated pairs to `data/curated_dpo_pairs.jsonl` |
| `GET` | `/adapters` | List registered adapters, eval metrics, and active flag |
| `POST` | `/reload-adapter` | Hot-load an adapter version (`v1`, `v0_base`, etc.) without restart |
| `POST` | `/rollback` | Revert immediately to the previous promoted adapter (or `v0_base`) |

---

## Google Colab T4 Training & Evaluation Workflow

Open [notebooks/colab_dpo_pipeline.ipynb](notebooks/colab_dpo_pipeline.ipynb) on a **Google Colab T4 GPU** runtime (or run the scripts sequentially):

```bash
pip install -q -r requirements-colab.txt

# 1. Mine real v0_base failures from seed_train_pool.jsonl
python scripts/collect_baseline_failures.py \
  --model_id Qwen/Qwen2.5-1.5B-Instruct \
  --train_pool data/seed_train_pool.jsonl \
  --output_jsonl data/curated_dpo_pairs.jsonl \
  --batch_size 8 \
  --auto_promote

# 2. Train batched 4-bit QLoRA DPO adapter (T4 fp16=True, ref_model=None)
python training/train_dpo.py \
  --model_id Qwen/Qwen2.5-1.5B-Instruct \
  --data_path data/curated_dpo_pairs.jsonl \
  --output_dir adapters/v1 \
  --version v1 \
  --beta 0.1 \
  --epochs 3 \
  --lr 1e-5

# 3. Run automated pre-promotion evaluation gate
python eval/eval_gate.py \
  --model_id Qwen/Qwen2.5-1.5B-Instruct \
  --candidate_adapter adapters/v1 \
  --version v1 \
  --batch_size 8

# 4. Generate benchmark plots in assets/
python eval/plot_results.py \
  --history_path logs/training_history.jsonl \
  --eval_json logs/eval_v1_vs_base.json \
  --output_dir assets \
  --version v1
```

After Colab finishes, extract `finpolicy_v1_artifacts.zip` into the repo root and hot-load `v1` via `POST /reload-adapter` (or Tab 1 in Gradio) with `MOCK_MODE=false`.

---

## Benchmark Results (Ready for Colab T4 Run)

> Run `notebooks/colab_dpo_pipeline.ipynb` on a Colab T4 GPU to populate the live `Qwen/Qwen2.5-1.5B-Instruct` benchmark figures and charts below (`logs/eval_v1_vs_base.json` and `assets/*.png`).

| Metric (Held-Out Splits) | `v0_base` | `v1` (QLoRA DPO) | Delta |
| :--- | :---: | :---: | :---: |
| JSON Schema Validity (`eval_failure_set`) | _TBD_ | _TBD_ | _TBD_ |
| GL Code Exact Accuracy (`eval_failure_set`) | _TBD_ | _TBD_ | _TBD_ |
| Policy Status Accuracy (`eval_failure_set`) | _TBD_ | _TBD_ | _TBD_ |
| Policy Flag Macro-F1 (`eval_failure_set`) | _TBD_ | _TBD_ | _TBD_ |
| Mean Composite Score 0–5 (`eval_failure_set`) | _TBD_ | _TBD_ | _TBD_ |
| Pairwise Net Win-Rate Uplift (`v1` vs `v0_base`) | — | _TBD_ | _TBD_ |
| Standard Regression Pass Rate (`eval_regression_set`) | _TBD_ | _TBD_ | _TBD_ |

![DPO Training Curves](assets/dpo_training_curves.png)
![Evaluation Comparison](assets/eval_comparison.png)

---

## Repository Structure

```text
Finpolicy-DPO-alignment/
├── planning.md
├── README.md
├── requirements.txt
├── requirements-colab.txt
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── db.py
│   ├── inference.py
│   ├── policy_rules.py
│   └── api.py
├── ui/
│   └── gradio_app.py
├── training/
│   ├── __init__.py
│   └── train_dpo.py
├── eval/
│   ├── __init__.py
│   ├── eval_gate.py
│   └── plot_results.py
├── scripts/
│   ├── generate_dataset.py
│   └── collect_baseline_failures.py
├── tests/
│   ├── test_policy_rules_and_dataset.py
│   ├── test_phase3_backend.py
│   ├── test_phase4_gradio.py
│   └── test_phase5_pipeline.py
├── data/
│   ├── seed_train_pool.jsonl
│   ├── eval_failure_set.jsonl
│   └── eval_regression_set.jsonl
├── adapters/
│   └── registry.json
├── logs/
├── notebooks/
│   └── colab_dpo_pipeline.ipynb
└── assets/
```
