"""
File: backend/app/main.py

Purpose:
Entry point of the backend. Creates the FastAPI application, loads the shared
resources once at startup and registers the API routers.

Run from the ``backend`` folder::

    uvicorn app.main:app --reload
"""

# [1] Imports — Loads FastAPI, the settings, the medicine database, the OCR engine, the Gemini service
#     and the routers.
from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.database import get_repository
from app.dependencies import build_container
from app.ocr.strip_ocr import get_strip_engine
from app.routers import analysis, dashboard
from app.services.llm_service import get_llm_service
from app.services.prescription_service import configure_tesseract

logger = logging.getLogger(__name__)


# [2] Logging Setup — Sends log messages to the console and quiets noisy third-party libraries.
def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    # Third-party libraries are noisy at INFO level.
    for noisy in ("httpx", "httpx2", "google_genai", "PIL", "matplotlib", "urllib3", "multipart"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# [3] Application Startup and Shutdown — Loads the medicine database, finds Tesseract, builds the shared
#     AppContainer, marks interrupted jobs as failed and warms the OCR models; stops the analysis worker
#     on shutdown.
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load the medicine database, find Tesseract, warm the OCR models."""
    settings = get_settings()
    configure_logging(settings.log_level)
    repository = get_repository()
    tesseract_version = configure_tesseract(settings)
    container = build_container(settings, repository, get_strip_engine(), get_llm_service(), tesseract_version)
    interrupted = container.store.mark_interrupted()
    if interrupted:
        logger.warning("Marked %d interrupted analysis job(s) as failed", interrupted)
    if settings.warm_models_on_startup:
        container.warm_models_async()
    logger.info(
        "Ready: %s products, Tesseract %s, Gemini %s",
        repository.stats()["products"], tesseract_version or "missing",
        "configured" if container.llm.available else "not configured",
    )
    app.state.container = container
    yield
    container.analysis.shutdown()


# [4] Application Initialization and Middleware — Creates the FastAPI instance and configures CORS so
#     the frontend can call the backend.
def create_app(lifespan_handler=lifespan) -> FastAPI:
    """Build the app; tests pass their own lifespan to inject lightweight services."""
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version="2.0.0", lifespan=lifespan_handler)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # [5] Error Handlers and Router Registration — Turns errors into JSON responses and registers the
    #     analysis and dashboard routes.
    register_exception_handlers(app)
    app.include_router(analysis.router)
    app.include_router(dashboard.router)
    return app


# [6] Application Instance — The object Uvicorn serves (`uvicorn app.main:app`).
app = create_app()
