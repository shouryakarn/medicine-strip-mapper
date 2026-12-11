"""
File: backend/app/core/config.py

Purpose:
Central configuration. Every path, limit, threshold and matching weight is
defined here and can be overridden with MEDMAP_* environment variables or
backend/.env.

Every tunable value (paths, thresholds, weights, limits) lives here and can be
overridden through environment variables or ``backend/.env``. Paths default to
locations inside the ``backend`` folder so the project runs on any machine.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


# [7] Settings Class and App Options — Reads values from the environment / .env (prefix MEDMAP_); app
#     name, log level and CORS origins.
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        env_prefix="MEDMAP_",  # e.g. MEDMAP_MATCH_THRESHOLD=0.8 (avoids clashes with other tools' variables)
        extra="ignore",
        populate_by_name=True,
    )

    # ------------------------------------------------------------------ app
    app_name: str = "Medicine Strip to Prescription Mapper"
    log_level: str = "INFO"
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    # [8] File Paths — Locations of the medicine dataset, abbreviation CSVs, orientation model and
    #     storage folder.
    # ---------------------------------------------------------------- paths
    data_dir: Path = BACKEND_DIR / "data"
    storage_dir: Path = BACKEND_DIR / "storage"
    medicine_csv: Path = BACKEND_DIR / "data" / "medicines" / "filtered_medicines_cleaned.csv"
    abbreviations_dir: Path = BACKEND_DIR / "data" / "abbreviations"
    orientation_model_path: Path = BACKEND_DIR / "models" / "quad_vgg16_orientation_classifier.pth"
    tesseract_cmd: str | None = None  # auto-detected when empty

    # [9] Upload Limits — Maximum file size, maximum strip count and allowed file extensions.
    # -------------------------------------------------------------- uploads
    max_upload_mb: float = 15.0
    max_strip_images: int = 20
    strip_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".avif")
    prescription_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".pdf")

    # [10] OCR Options — GPU use, model warm-up, strip rotation mode, Tesseract timeout and PDF
    #     rendering.
    # ------------------------------------------------------------------ OCR
    use_gpu: bool = False
    warm_models_on_startup: bool = True
    # "adaptive": OCR 0/180 deg after orientation correction and only fall back
    # to 90/270 deg when nothing is found. "all": always OCR all four rotations.
    strip_ocr_rotations: Literal["adaptive", "all"] = "adaptive"
    prescription_ocr_timeout_s: int = 60
    pdf_render_dpi: int = 300
    pdf_min_text_chars: int = 40

    # [11] Image Quality Thresholds — Minimum resolution, sharpness, edge density, brightness, contrast
    #     and OCR text length.
    # ------------------------------------------------------ image validation
    strip_min_side_px: int = 200
    strip_warn_side_px: int = 350
    prescription_min_side_px: int = 400
    prescription_warn_side_px: int = 700
    min_sharpness: float = 25.0  # variance of Laplacian at a normalised scale
    warn_sharpness: float = 60.0
    min_edge_density: float = 0.015
    min_brightness: float = 35.0
    max_brightness: float = 240.0
    min_contrast: float = 12.0
    warn_contrast: float = 25.0
    min_ocr_chars: int = 12

    # [12] Matching Weights and Thresholds — Score weights (50/20/20/10), minimum candidate score, match
    #     threshold, ambiguity margin.
    # ------------------------------------------------------------- matching
    weight_ingredients: float = 0.50
    weight_name: float = 0.20
    weight_strength: float = 0.20
    weight_form: float = 0.10
    min_candidate_score: float = 0.45  # pairs below this can never be assigned
    match_threshold: float = 0.75  # assigned pairs at/above this may be "Matched"
    ambiguity_margin: float = 0.05  # best vs second-best closer than this -> verify
    strength_tolerance: float = 0.02  # relative tolerance when comparing strengths
    # When the prescription states a strength, "Matched" requires that strength to be
    # confirmed on the strip; unreadable strip strength -> "Needs Verification".
    require_strength_confirmation: bool = True

    # [13] Gemini Fallback Options — API key, model name, on/off switch, timeout and the per-analysis
    #     call limit.
    # ------------------------------------------------- LLM fallback (Gemini)
    # Key from Google AI Studio. GEMINI_API_KEY (or GOOGLE_API_KEY) in backend/.env.
    gemini_api_key: str | None = Field(default=None, validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"))
    gemini_model: str = "gemini-3.5-flash-lite"  # any Gemini text model id; MEDMAP_GEMINI_MODEL
    llm_enabled: bool = True
    llm_timeout_s: float = 60.0
    llm_max_calls_per_analysis: int = 4

    # [14] Derived Values — Runs/cache folders, upload size in bytes and whether Gemini can be used.
    @property
    def runs_dir(self) -> Path:
        return self.storage_dir / "runs"

    @property
    def cache_dir(self) -> Path:
        return self.storage_dir / "cache"

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def llm_available(self) -> bool:
        return bool(self.llm_enabled and self.gemini_api_key)


# [15] Settings Loader — Creates the Settings object once and makes sure the storage folders exist.
@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    return settings
