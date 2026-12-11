"""
File: backend/app/utils/file_handler.py

Purpose:
Everything that touches files: server-side upload validation and the file-based
job store (one folder per analysis with job.json, result.json, uploads and
reports).

Uploads are validated on the server (type, size, readable image/PDF) before
anything is written. Each analysis then gets its own folder::

    storage/runs/<id>/job.json          status and stage progress
    storage/runs/<id>/result.json       final AnalysisResult
    storage/runs/<id>/uploads/strips/   uploaded strip images
    storage/runs/<id>/uploads/prescription/
    storage/runs/<id>/work/             oriented strip images
    storage/runs/<id>/*.csv             reports

JSON is written atomically (temp file + rename) so a crash never leaves a
half-written file. No database server is needed.
"""

from __future__ import annotations

import io
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import Settings
from app.core.exceptions import NotFoundError, UploadValidationError
from app.models.schemas import STAGES, AnalysisResult, JobStage, JobStatus

# [55] File Helpers — Allowed id characters, UTC time, atomic writes (temp file + rename) and safe
#     stored file names.
_ID_CHARS = set("0123456789abcdef-")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def stored_upload_name(index: int, original: str, suffix: str) -> str:
    """Safe on-disk name for an upload (original names are kept in job.json)."""
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(original).stem)[:40] or "file"
    return f"{index:02d}_{stem}{suffix.lower()}"


# =========================================================== upload validation
# [56] File Content Checks — Confirms an image really opens (Pillow) and a PDF really opens and has
#     pages (pypdfium2).
def _check_image_bytes(filename: str, data: bytes) -> None:
    from PIL import Image

    try:
        import pillow_avif  # noqa: F401  (registers the AVIF decoder)
    except ImportError:
        pass
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
    except Exception as exc:
        raise UploadValidationError(f"'{filename}' is not a readable image file.", details={"file": filename}) from exc


def _check_pdf_bytes(filename: str, data: bytes) -> None:
    if not data.startswith(b"%PDF"):
        raise UploadValidationError(f"'{filename}' is not a valid PDF file.", details={"file": filename})
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
        pages = len(pdf)
        pdf.close()
    except Exception as exc:
        raise UploadValidationError(f"'{filename}' could not be opened as a PDF.", details={"file": filename}) from exc
    if pages == 0:
        raise UploadValidationError(f"'{filename}' has no pages.", details={"file": filename})


# [57] Upload Validation — Checks extension, empty file and size limit, then the file content.
def validate_upload(filename: str, data: bytes, kind: str, settings: Settings) -> str:
    """Validate one file (``kind`` is ``strip`` or ``prescription``); returns its normalised extension."""
    allowed = settings.strip_extensions if kind == "strip" else settings.prescription_extensions
    suffix = Path(filename or "").suffix.lower()
    if suffix not in allowed:
        raise UploadValidationError(
            f"'{filename}' has an unsupported file type. Allowed: {', '.join(allowed)}.",
            details={"file": filename, "allowed": list(allowed)},
        )
    if not data:
        raise UploadValidationError(f"'{filename}' is empty.", details={"file": filename})
    if len(data) > settings.max_upload_bytes:
        raise UploadValidationError(
            f"'{filename}' is larger than {settings.max_upload_mb:g} MB.", details={"file": filename, "bytes": len(data)}
        )
    if suffix == ".pdf":
        _check_pdf_bytes(filename, data)
    else:
        _check_image_bytes(filename, data)
    return suffix


# [58] Strip Count Validation — Requires between 1 and the configured maximum number of strip images.
def validate_strip_count(count: int, settings: Settings) -> None:
    if count == 0:
        raise UploadValidationError("Upload at least one medicine strip image.")
    if count > settings.max_strip_images:
        raise UploadValidationError(f"Upload at most {settings.max_strip_images} strip images per analysis.")


# =================================================================== job store
# [59] Job Store and Folder Paths — One folder per analysis; ids are checked (blocks path traversal) and
#     folder paths are built.
class JobStore:
    """One folder per analysis under ``storage/runs/<id>``."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    # ------------------------------------------------------------- paths
    def job_dir(self, job_id: str) -> Path:
        # Only ids this store generated are accepted (also blocks path traversal).
        if not job_id or not set(job_id) <= _ID_CHARS:
            raise NotFoundError(f"Analysis '{job_id}' was not found.")
        return self.runs_dir / job_id

    def strips_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "uploads" / "strips"

    def prescription_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "uploads" / "prescription"

    def work_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "work"

    def report_path(self, job_id: str, kind: str) -> Path:
        return self.job_dir(job_id) / f"{kind}.csv"

    # ------------------------------------------------------------ create
    # [60] Job Creation — Generates a time-based id, creates the folders and writes job.json with all
    #     stages pending.
    def create(self, prescription_name: str, strip_names: list[str]) -> JobStatus:
        job_id = utcnow().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        for sub in (self.strips_dir(job_id), self.prescription_dir(job_id), self.work_dir(job_id)):
            sub.mkdir(parents=True, exist_ok=True)
        job = JobStatus(
            id=job_id,
            created_at=utcnow(),
            prescription_name=prescription_name,
            strip_names=strip_names,
            stages=[JobStage(key=key, label=label) for key, label in STAGES],
        )
        self.save(job)
        return job

    # -------------------------------------------------------------- read
    # [61] Reading Jobs and Results — Loads job.json / result.json and lists all jobs newest first.
    def get(self, job_id: str) -> JobStatus:
        path = self.job_dir(job_id) / "job.json"
        if not path.exists():
            raise NotFoundError(f"Analysis '{job_id}' was not found.")
        with self._lock:
            return JobStatus.model_validate_json(path.read_text(encoding="utf-8"))

    def get_result(self, job_id: str) -> AnalysisResult | None:
        path = self.job_dir(job_id) / "result.json"
        if not path.exists():
            return None
        return AnalysisResult.model_validate_json(path.read_text(encoding="utf-8"))

    def list(self) -> list[JobStatus]:
        """All jobs, newest first."""
        jobs: list[JobStatus] = []
        for path in self.runs_dir.glob("*/job.json"):
            try:
                jobs.append(JobStatus.model_validate_json(path.read_text(encoding="utf-8")))
            except Exception:
                continue  # unreadable or foreign folder
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs

    # ------------------------------------------------------------- write
    # [62] Saving Jobs, Results and Reports — Writes job.json, result.json and CSV files atomically.
    def save(self, job: JobStatus) -> None:
        with self._lock:
            atomic_write_text(self.job_dir(job.id) / "job.json", job.model_dump_json(indent=1))

    def save_result(self, result: AnalysisResult) -> None:
        atomic_write_text(self.job_dir(result.id) / "result.json", result.model_dump_json(indent=1))

    def save_report(self, job_id: str, kind: str, csv_text: str) -> Path:
        path = self.report_path(job_id, kind)
        atomic_write_text(path, csv_text)
        return path

    # [63] Stage Progress Updates — Updates a stage's state, detail and progress and saves job.json
    #     (what the frontend polls).
    def set_stage(
        self,
        job: JobStatus,
        key: str,
        state: str,
        detail: str | None = None,
        progress: float | None = None,
    ) -> None:
        with self._lock:
            for stage in job.stages:
                if stage.key != key:
                    continue
                if state == "running" and stage.started_at is None:
                    stage.started_at = utcnow()
                if state in {"done", "failed", "skipped"}:
                    stage.finished_at = utcnow()
                stage.state = state  # type: ignore[assignment]
                if detail is not None:
                    stage.detail = detail
                if progress is not None:
                    stage.progress = progress
            if state == "running":
                job.current_stage = key
            self.save(job)

    # [64] Interrupted Job Recovery — At startup, marks jobs left queued/running by a stopped server as
    #     failed.
    def mark_interrupted(self) -> int:
        """Jobs left queued/running by a previous process can never finish."""
        count = 0
        for job in self.list():
            if job.state in {"queued", "running"}:
                job.state = "failed"
                job.error = "The server stopped before this analysis finished. Please run it again."
                job.finished_at = utcnow()
                for stage in job.stages:
                    if stage.state == "running":
                        stage.state = "failed"
                self.save(job)
                count += 1
        return count
