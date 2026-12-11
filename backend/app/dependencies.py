"""
File: backend/app/dependencies.py

Purpose:
Holds the shared objects that are created once at startup and hands them to the
routers through FastAPI's dependency system.

The medicine database, OCR models and Gemini client are expensive to create,
so ``main.py`` builds one :class:`AppContainer` in its lifespan and stores it
on ``app.state``. Routers receive it with ``Depends(get_container)``.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

from fastapi import Request

from app.core.config import Settings
from app.database import MedicineRepository
from app.ocr.strip_ocr import StripOcrEngine
from app.services.analysis_service import AnalysisService
from app.services.llm_service import LLMService
from app.services.medicine_service import MedicineResolver
from app.services.prescription_service import PrescriptionService
from app.utils.file_handler import JobStore

logger = logging.getLogger(__name__)


# [31] Shared Object Container — AppContainer holds the settings, database, resolver, job store, OCR
#     engine, Gemini service and analysis service.
@dataclass
class AppContainer:
    settings: Settings
    repository: MedicineRepository
    resolver: MedicineResolver
    store: JobStore
    engine: StripOcrEngine
    llm: LLMService
    analysis: AnalysisService
    tesseract_version: str | None = None
    warmup_error: str | None = None
    _warm_thread: threading.Thread | None = field(default=None, repr=False)

    # [32] Background Model Warm-up — Loads the OCR models in a background thread so the first analysis
    #     starts sooner.
    def warm_models_async(self) -> None:
        """Load the OCR models in the background so the first analysis starts faster."""

        def _warm() -> None:
            try:
                self.engine.ensure_loaded()
                logger.info("OCR models loaded")
            except Exception as exc:
                self.warmup_error = str(exc)
                logger.exception("Could not load OCR models")

        self._warm_thread = threading.Thread(target=_warm, name="model-warmup", daemon=True)
        self._warm_thread.start()


# [33] Container Construction — Creates the resolver, job store, prescription service and analysis
#     service and wires them together.
def build_container(settings: Settings, repository: MedicineRepository, engine: StripOcrEngine,
                    llm: LLMService, tesseract_version: str | None) -> AppContainer:
    resolver = MedicineResolver(repository)
    store = JobStore(settings.runs_dir)
    prescription = PrescriptionService(resolver, settings)
    analysis = AnalysisService(store, settings, resolver, lambda: engine, prescription, llm)
    return AppContainer(
        settings=settings, repository=repository, resolver=resolver, store=store, engine=engine,
        llm=llm, analysis=analysis, tesseract_version=tesseract_version,
    )


# [34] Router Dependency — Gives each request the container via Depends(get_container).
def get_container(request: Request) -> AppContainer:
    return request.app.state.container
