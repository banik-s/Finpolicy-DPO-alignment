"""FastAPI serving backend for expense policy inference, two-stage curation, and adapter management."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.db import ConflictError, Database, NotFoundError
from app.inference import InferenceEngine
from app.policy_rules import validate_schema


class PredictRequest(BaseModel):
    expense_input: str = Field(..., min_length=1)
    adapter_version: str = "active"


class PredictResponse(BaseModel):
    raw_response: str
    parsed_json: dict[str, Any] | None
    schema_valid: bool
    validation_errors: list[str]
    adapter_version: str
    latency_ms: float


class FeedbackRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    model_response: str = Field(..., min_length=1)
    thumbs_up: bool
    suggested_correction: str | None = None
    failure_tag: str | None = None
    adapter_version: str | None = None


class CurateRequest(BaseModel):
    action: Literal["PROMOTE", "DISMISS"]
    chosen_response: str | None = None


class ReloadAdapterRequest(BaseModel):
    version: str = Field(..., min_length=1)


def _resolve_adapter_path(settings: Settings, adapter_row: dict[str, Any]) -> Path | None:
    raw_path = adapter_row.get("adapter_path")
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = settings.repo_root / candidate
    return candidate


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    db = Database(db_path=cfg.db_path, registry_path=cfg.adapter_registry_path)
    db.init_db()

    active_row = db.get_active_adapter()
    active_version = active_row["version"]
    active_path = _resolve_adapter_path(cfg, active_row)
    engine = InferenceEngine(
        cfg,
        active_version=active_version,
        active_adapter_path=active_path,
    )

    api = FastAPI(
        title="Finpolicy Expense Audit & DPO Alignment API",
        version="1.0.0",
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    api.state.settings = cfg
    api.state.db = db
    api.state.engine = engine

    @api.get("/health")
    def health(request: Request) -> dict[str, Any]:
        app_db: Database = request.app.state.db
        app_engine: InferenceEngine = request.app.state.engine
        counts = app_db.get_counts()
        return {
            "status": "ok",
            "adapter_version": app_engine.active_version,
            "base_model_id": app_engine.base_model_id,
            "device": app_engine.device,
            "mock_mode": app_engine.mock_mode,
            "pending_count": counts["pending_count"],
            "curated_count": counts["curated_count"],
        }

    @api.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        app_db: Database = request.app.state.db
        app_engine: InferenceEngine = request.app.state.engine

        version_override = payload.adapter_version
        if version_override not in ("active", "", None) and version_override != app_engine.active_version:
            if not app_engine.mock_mode and version_override != "v0_base":
                row = app_db.get_adapter(version_override)
                if row is None:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Adapter version {version_override!r} is not registered.",
                    )

        raw_response, used_version, latency_ms = app_engine.predict(
            payload.expense_input,
            version_override=version_override,
        )
        validation = validate_schema(raw_response)
        return PredictResponse(
            raw_response=raw_response,
            parsed_json=validation.parsed if validation.is_valid else validation.parsed,
            schema_valid=validation.is_valid,
            validation_errors=validation.errors,
            adapter_version=used_version,
            latency_ms=latency_ms,
        )

    @api.post("/feedback")
    def submit_feedback(payload: FeedbackRequest, request: Request) -> dict[str, Any]:
        app_db: Database = request.app.state.db
        app_engine: InferenceEngine = request.app.state.engine
        version = payload.adapter_version or app_engine.active_version
        record = app_db.insert_feedback(
            adapter_version=version,
            prompt=payload.prompt,
            model_response=payload.model_response,
            thumbs_up=payload.thumbs_up,
            suggested_correction=payload.suggested_correction,
            failure_tag=payload.failure_tag,
        )
        return {"ok": True, "item": record}

    @api.get("/pending")
    def list_pending(request: Request, limit: int = 100) -> dict[str, Any]:
        app_db: Database = request.app.state.db
        items = app_db.list_pending_feedback(limit=limit)
        return {"items": items, "total": len(items)}

    @api.post("/curate/{feedback_id}")
    def curate_feedback(
        feedback_id: int,
        payload: CurateRequest,
        request: Request,
    ) -> dict[str, Any]:
        app_db: Database = request.app.state.db
        if payload.action == "DISMISS":
            try:
                updated = app_db.dismiss_feedback(feedback_id)
            except NotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            return {"ok": True, "action": "DISMISS", "item": updated}

        # PROMOTE requires strict schema validation on chosen_response
        if not payload.chosen_response or not payload.chosen_response.strip():
            raise HTTPException(
                status_code=400,
                detail="chosen_response is required when action is PROMOTE.",
            )
        validation = validate_schema(payload.chosen_response)
        if not validation.is_valid:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "chosen_response failed strict policy JSON validation.",
                    "errors": validation.errors,
                },
            )
        canonical_chosen = payload.chosen_response.strip()
        try:
            curated = app_db.promote_feedback(feedback_id, canonical_chosen)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"ok": True, "action": "PROMOTE", "curated_pair": curated}

    @api.post("/export-dpo")
    def export_dpo(request: Request) -> dict[str, Any]:
        app_db: Database = request.app.state.db
        app_cfg: Settings = request.app.state.settings
        count, out_path = app_db.export_curated_dpo_jsonl(app_cfg.export_dpo_path)
        return {
            "ok": True,
            "exported_count": count,
            "file_path": str(out_path),
        }

    @api.get("/adapters")
    def list_adapters(request: Request) -> dict[str, Any]:
        app_db: Database = request.app.state.db
        app_engine: InferenceEngine = request.app.state.engine
        return {
            "active_version": app_engine.active_version,
            "adapters": app_db.list_adapters(),
        }

    @api.post("/reload-adapter")
    def reload_adapter(payload: ReloadAdapterRequest, request: Request) -> dict[str, Any]:
        app_db: Database = request.app.state.db
        app_engine: InferenceEngine = request.app.state.engine
        app_cfg: Settings = request.app.state.settings

        version = payload.version.strip()
        row = app_db.get_adapter(version)
        if row is None:
            disk_dir = app_cfg.adapters_dir / version
            if (disk_dir / "adapter_config.json").exists():
                row = app_db.register_adapter_version(
                    version=version,
                    adapter_path=str(disk_dir),
                    promoted=False,
                    is_active=False,
                )
            else:
                raise HTTPException(
                    status_code=404,
                    detail=f"Adapter version {version!r} not found in DB or {disk_dir}.",
                )

        adapter_path = _resolve_adapter_path(app_cfg, row)
        try:
            app_engine.reload_adapter(version, adapter_path)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        updated = app_db.set_active_adapter(version)
        return {
            "ok": True,
            "active_version": updated["version"],
            "adapter": updated,
        }

    @api.post("/rollback")
    def rollback(request: Request) -> dict[str, Any]:
        app_db: Database = request.app.state.db
        app_engine: InferenceEngine = request.app.state.engine
        app_cfg: Settings = request.app.state.settings

        previous_version = app_engine.active_version
        target = app_db.get_rollback_target(previous_version)
        target_path = _resolve_adapter_path(app_cfg, target)
        try:
            app_engine.reload_adapter(target["version"], target_path)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        updated = app_db.set_active_adapter(target["version"])
        return {
            "ok": True,
            "previous_version": previous_version,
            "active_version": updated["version"],
            "adapter": updated,
        }

    return api


app = create_app()

