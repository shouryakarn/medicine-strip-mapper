"""
File: backend/app/routers/dashboard.py

Purpose:
HTTP endpoints for dashboard statistics and the system health check.

"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.dependencies import AppContainer, get_container
from app.models.schemas import DashboardStats, HealthResponse
from app.services.report_service import dashboard_stats

router = APIRouter(prefix="/api", tags=["dashboard"])


# [190] Dashboard Endpoint — Returns totals computed from all stored analyses.
@router.get("/dashboard", response_model=DashboardStats)
def dashboard(container: AppContainer = Depends(get_container)) -> DashboardStats:
    return dashboard_stats(container.store.list())


# [191] Health Endpoint — Reports database size, Tesseract version, OCR model and Gemini status, and any
#     problems.
@router.get("/health", response_model=HealthResponse)
def health(container: AppContainer = Depends(get_container)) -> HealthResponse:
    issues: list[str] = []
    if container.tesseract_version is None:
        issues.append("Tesseract OCR was not found; prescription images cannot be read (PDF text still works).")
    if container.warmup_error:
        issues.append(f"OCR models failed to load: {container.warmup_error}")
    return HealthResponse(
        status="degraded" if issues else "ok",
        app=container.settings.app_name,
        medicine_database=container.repository.stats(),
        tesseract=container.tesseract_version,
        ocr_models_loaded=container.engine.loaded,
        llm_configured=container.llm.available,
        llm_model=container.llm.model,
        issues=issues,
    )
