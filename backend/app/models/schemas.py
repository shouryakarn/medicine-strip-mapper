"""
File: backend/app/models/schemas.py

Purpose:
Pydantic models for the data passed between services and returned by the API.

Two groups:

* **Medicine data** - a strip image and a prescription line are both reduced to
  the same fields (ingredients, strengths, dosage form, names) so they can be
  compared field by field instead of comparing raw OCR text.
* **Analysis jobs** - job status and stages, final results, history, dashboard
  and health responses returned by the API.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

# =============================================================== medicine data


# [192] Quality and Evidence Models — Image quality report and the evidence behind each detected strip
#     ingredient.
class QualityReportModel(BaseModel):
    width: int
    height: int
    sharpness: float
    edge_density: float
    brightness: float
    contrast: float
    status: Literal["ok", "warning", "rejected"]
    issues: list[str] = []
    warnings: list[str] = []


class IngredientEvidenceModel(BaseModel):
    ingredient: str
    count: int
    tier: Literal["strict", "relaxed", "partner", "brand", "llm"]
    samples: list[str] = []


# [193] Strip Profile — Everything learned about one strip: status, OCR text, ingredients, brand,
#     strengths, form.
class StripProfile(BaseModel):
    image_name: str
    stored_name: str
    oriented_name: str | None = None
    status: Literal["ok", "rejected", "ocr_failed", "error"] = "ok"
    messages: list[str] = []
    quality: QualityReportModel | None = None
    fine_angle: float | None = None
    vgg_angle: int | None = None
    rotations_read: list[int] = []
    ocr_texts: dict[str, str] = {}
    ocr_readable: bool = False
    ocr_quality: float = 0.0
    ingredients: list[str] = []
    ingredient_evidence: list[IngredientEvidenceModel] = []
    composition_source: Literal[
        "ocr", "ocr_with_partner", "ocr_with_brand", "brand", "llm_verified", "none"
    ] = "none"
    composition_in_database: bool = False
    brand: str | None = None
    brand_products: list[str] = []
    strengths: list[str] = []
    # unit-less numbers on the strip that are plausible strengths (brand-adjacent,
    # or a known strength of a detected ingredient), e.g. 'Atorva 40'
    strength_numbers: list[float] = []
    dosage_form: str | None = None
    llm_used: bool = False
    processing_seconds: float = 0.0

    @property
    def display_text(self) -> str:
        """Best single OCR reading (rotation with most letters)."""
        if not self.ocr_texts:
            return ""
        return max(self.ocr_texts.values(), key=lambda t: sum(c.isalpha() for c in t))


# [194] Prescription Item and Result — One prescription line (name, strength, schedule, resolved
#     ingredients) and the whole prescription.
class PrescriptionItem(BaseModel):
    record_number: int
    medicine_name: str
    normalized_name: str | None = None
    dosage_form: str | None = None
    strength_text: str | None = None
    strengths: list[str] = []
    dose_pattern: str | None = None
    dose_pattern_meaning: str | None = None
    frequency: str | None = None
    frequency_meaning: str | None = None
    duration: str | None = None
    instructions: str | None = None
    ingredients: list[str] = []
    resolution_source: str = "unresolved"
    resolution_verified: bool = False
    matched_product: str | None = None
    resolution_candidates: list[dict] = []
    ambiguous: bool = False
    notes: list[str] = []
    raw_text: str | None = None


class PrescriptionResult(BaseModel):
    source_file: str
    input_type: Literal["pdf_text", "pdf_ocr", "image_ocr"]
    quality: QualityReportModel | None = None
    ocr_text: str = ""
    items: list[PrescriptionItem] = []
    messages: list[str] = []
    llm_used: bool = False


# [195] Scores and Match Results — Component scores, one candidate pair, one strip's final match and one
#     line's status.
class ScoreBreakdown(BaseModel):
    ingredients: float | None = None
    name: float | None = None
    strength: float | None = None
    dosage_form: float | None = None
    total: float = 0.0


class CandidateScore(BaseModel):
    record_number: int
    medicine_name: str
    compatible: bool
    rejection_reason: str | None = None
    scores: ScoreBreakdown
    strength_verdict: str = "unknown"
    form_verdict: str = "unknown"
    ingredient_relation: str = "unknown"  # identical | subset | superset | overlap | disjoint | unknown


class MatchResult(BaseModel):
    image_name: str
    stored_name: str
    oriented_name: str | None = None
    extracted_text: str = ""
    strip_ingredients: list[str] = []
    strip_strengths: list[str] = []
    strip_dosage_form: str | None = None
    strip_brand: str | None = None
    record_number: int | None = None
    prescription_medicine: str | None = None
    prescription_ingredients: list[str] = []
    prescription_strength: str | None = None
    prescription_dosage_form: str | None = None
    prescription_frequency: str | None = None
    prescription_duration: str | None = None
    prescription_instructions: str | None = None
    scores: ScoreBreakdown = Field(default_factory=ScoreBreakdown)
    confidence: float = 0.0  # heuristic 0-100, not a probability
    confidence_label: Literal["High", "Medium", "Low", "None"] = "None"
    status: Literal["Matched", "Needs Verification", "Unmatched"] = "Unmatched"
    reasons: list[str] = []
    second_best: CandidateScore | None = None
    candidates: list[CandidateScore] = []


class PrescriptionItemStatus(BaseModel):
    record_number: int
    medicine_name: str
    ingredients: list[str] = []
    strength: str | None = None
    status: Literal["Matched", "Needs Verification", "No Strip"] = "No Strip"
    matched_strips: list[str] = []
    notes: list[str] = []


# ================================================================ analysis jobs

# [196] Job States and Stages — The six processing stages and the state of each one.
JobState = Literal["queued", "running", "completed", "failed"]
StageState = Literal["pending", "running", "done", "failed", "skipped"]

STAGES: list[tuple[str, str]] = [
    ("validating", "Validating uploads"),
    ("strips", "Reading medicine strips"),
    ("prescription", "Reading prescription"),
    ("resolving", "Identifying medicines"),
    ("matching", "Matching strips to prescription"),
    ("report", "Preparing results"),
]


class JobStage(BaseModel):
    key: str
    label: str
    state: StageState = "pending"
    detail: str | None = None
    progress: float | None = None  # 0-1 where measurable
    started_at: datetime | None = None
    finished_at: datetime | None = None


class StatusCounts(BaseModel):
    matched: int = 0
    needs_verification: int = 0
    unmatched: int = 0


# [197] Job Status and Final Result — job.json contents and the full AnalysisResult saved as
#     result.json.
class JobStatus(BaseModel):
    id: str
    state: JobState = "queued"
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    prescription_name: str
    strip_names: list[str]
    prescription_file: str | None = None  # stored file name
    strip_files: list[str] = []  # stored file names, same order as strip_names
    stages: list[JobStage]
    current_stage: str | None = None
    error: str | None = None
    counts: StatusCounts | None = None
    duration_seconds: float | None = None


class AnalysisResult(BaseModel):
    id: str
    created_at: datetime
    finished_at: datetime
    duration_seconds: float
    prescription: PrescriptionResult | None
    strips: list[StripProfile]
    matches: list[MatchResult]
    item_statuses: list[PrescriptionItemStatus]
    counts: StatusCounts
    messages: list[str] = []
    llm_calls: int = 0
    settings_snapshot: dict = {}


# [198] History, Dashboard and Health Responses — Response shapes for the history list, dashboard and
#     health check.
class AnalysisSummary(BaseModel):
    id: str
    state: JobState
    created_at: datetime
    finished_at: datetime | None = None
    prescription_name: str
    strip_count: int
    counts: StatusCounts | None = None
    error: str | None = None
    duration_seconds: float | None = None


class DashboardStats(BaseModel):
    total_analyses: int
    completed_analyses: int
    failed_analyses: int
    running_analyses: int
    strips_processed: int
    matched: int
    needs_verification: int
    unmatched: int
    average_duration_seconds: float | None
    recent: list[AnalysisSummary]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app: str
    medicine_database: dict
    tesseract: str | None
    ocr_models_loaded: bool
    llm_configured: bool
    llm_provider: str = "Google Gemini"
    llm_model: str | None = None
    issues: list[str] = []
