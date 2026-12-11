"""
File: backend/app/services/analysis_service.py

Purpose:
Coordinates one complete analysis. Validates and stores the uploads, queues the
job, then runs the six stages in a background thread by calling the other
services.

``start`` validates and stores the uploads, creates the job and queues it.
``run`` then executes in a background worker thread, one stage after another
(progress is reported live through ``job.json``):

1. ``validating``   - uploaded files are present           (file_handler)
2. ``strips``       - quality, orientation, OCR, composition (strip_service)
3. ``prescription`` - PDF text layer or OCR, parsing        (prescription_service)
4. ``resolving``    - medicine names -> ingredients          (medicine_service)
5. ``matching``     - pair scoring + Hungarian assignment    (matching_service)
6. ``report``       - result.json and CSV reports           (report_service)

The Gemini fallback (``llm_service``) is consulted only for items the
deterministic steps could not handle, and its proposals are verified first.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from app.core.config import Settings
from app.core.exceptions import PrescriptionUnreadableError
from app.models.schemas import AnalysisResult, JobStatus, PrescriptionResult, StatusCounts, StripProfile
from app.ocr.strip_ocr import StripOcrEngine
from app.services.llm_service import CallBudget, LLMService
from app.services.matching_service import assign
from app.services.medicine_service import MedicineResolver, resolve_items
from app.services.prescription_service import PrescriptionService
from app.services.report_service import REPORT_KINDS, build_csv
from app.services.strip_service import StripService
from app.utils.file_handler import JobStore, stored_upload_name, utcnow, validate_strip_count, validate_upload

logger = logging.getLogger(__name__)


# [42] Service Setup — Keeps the shared dependencies; a one-thread pool makes analyses run one at a
#     time.
class AnalysisService:
    def __init__(
        self,
        store: JobStore,
        settings: Settings,
        resolver: MedicineResolver,
        engine_factory: Callable[[], StripOcrEngine],
        prescription_service: PrescriptionService,
        llm: LLMService,
    ) -> None:
        self.store = store
        self.settings = settings
        self.resolver = resolver
        self.engine_factory = engine_factory
        self.prescription_service = prescription_service
        self.llm = llm
        # One analysis at a time: the OCR models are heavy and not thread-safe.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis")

    # ------------------------------------------------------------- control
    # [43] Analysis Start and Upload Validation — Checks strip count and every file's type, size and
    #     content before anything is written.
    def start(
        self,
        prescription_name: str,
        prescription_data: bytes,
        strips: list[tuple[str, bytes]],
    ) -> JobStatus:
        """Validate and store the uploads, create the job and queue it.

        ``strips`` is a list of ``(file name, bytes)``. Everything is validated
        before anything is written to disk.
        """
        validate_strip_count(len(strips), self.settings)
        prescription_suffix = validate_upload(prescription_name, prescription_data, "prescription", self.settings)
        strip_suffixes = [validate_upload(name, data, "strip", self.settings) for name, data in strips]

        # [44] Job Creation and File Storage — Creates the job folder and job.json, saves the files
        #     under safe names, then queues the job.
        job = self.store.create(prescription_name, [name for name, _ in strips])
        job.prescription_file = stored_upload_name(0, job.prescription_name, prescription_suffix)
        (self.store.prescription_dir(job.id) / job.prescription_file).write_bytes(prescription_data)
        for index, ((name, data), suffix) in enumerate(zip(strips, strip_suffixes), start=1):
            stored = stored_upload_name(index, name, suffix)
            (self.store.strips_dir(job.id) / stored).write_bytes(data)
            job.strip_files.append(stored)
        self.store.save(job)
        self.submit(job.id)
        return job

    # [45] Background Queue — Hands the job to the worker thread; shutdown() cancels jobs that have not
    #     started.
    def submit(self, job_id: str) -> None:
        self._executor.submit(self._run_safely, job_id)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    # [46] Failure Handling — Runs the job and marks it failed (with the error) if any exception
    #     escapes.
    def _run_safely(self, job_id: str) -> None:
        job = self.store.get(job_id)
        try:
            self.run(job)
        except Exception as exc:  # report any unexpected failure on the job
            logger.exception("Analysis %s failed", job_id)
            job.state = "failed"
            job.error = f"Processing failed: {exc}"
            job.finished_at = utcnow()
            for stage in job.stages:
                if stage.state == "running":
                    stage.state = "failed"
            self.store.save(job)

    # ----------------------------------------------------------------- run
    # [47] Run Setup — Marks the job running and creates the Gemini call budget for this analysis.
    def run(self, job: JobStatus) -> AnalysisResult:
        started = time.perf_counter()
        job.state = "running"
        job.started_at = utcnow()
        self.store.save(job)
        budget = CallBudget(self.settings.llm_max_calls_per_analysis)
        messages: list[str] = []

        # [48] Stage 1: Validating — Confirms the stored prescription and strip files still exist.
        self.store.set_stage(job, "validating", "running")
        strip_dir = self.store.strips_dir(job.id)
        strip_paths = [strip_dir / name for name in job.strip_files]
        missing = [p.name for p in strip_paths if not p.exists()]
        prescription_path = self.store.prescription_dir(job.id) / (job.prescription_file or "")
        if missing or not prescription_path.is_file():
            raise RuntimeError("Uploaded files are missing from storage.")
        self.store.set_stage(job, "validating", "done", detail=f"{len(strip_paths)} strip image(s), 1 prescription")

        # [49] Stage 2: Strip Processing — Loads the OCR models, runs StripService on each strip, then
        #     lets Gemini help with readable strips that have no ingredients.
        self.store.set_stage(job, "strips", "running", detail="Loading OCR models", progress=0.0)
        engine = self.engine_factory()
        engine.ensure_loaded()
        strip_service = StripService(engine, self.resolver, self.settings)
        work_dir = self.store.work_dir(job.id)
        strips: list[StripProfile] = []
        for index, (path, original) in enumerate(zip(strip_paths, job.strip_names), start=1):
            self.store.set_stage(
                job, "strips", "running", detail=f"Strip {index} of {len(strip_paths)}: {original}",
                progress=(index - 1) / max(1, len(strip_paths)),
            )
            try:
                profile = strip_service.process(path, original, work_dir)
            except Exception as exc:
                logger.exception("Strip %s failed", original)
                profile = StripProfile(image_name=original, stored_name=path.name, status="error",
                                       messages=[f"Processing failed: {exc}"])
            strips.append(profile)
        self.llm.fill_strip_ingredients(strips, self.resolver, budget)
        readable = sum(1 for s in strips if s.status == "ok")
        self.store.set_stage(job, "strips", "done", detail=f"{readable} of {len(strips)} strip(s) readable", progress=1.0)

        # [50] Stage 3: Prescription Processing — Extracts prescription lines with PrescriptionService;
        #     Gemini is tried only if no line was found.
        self.store.set_stage(job, "prescription", "running", detail=job.prescription_name)
        prescription: PrescriptionResult | None = None
        try:
            prescription = self.prescription_service.extract(prescription_path, job.prescription_name)
            if not prescription.items and prescription.ocr_text.strip():
                self.llm.fill_prescription_lines(prescription, budget)
            detail = f"{len(prescription.items)} medicine line(s) found"
            self.store.set_stage(job, "prescription", "done", detail=detail)
        except PrescriptionUnreadableError as exc:
            messages.append(str(exc))
            self.store.set_stage(job, "prescription", "failed", detail=str(exc))
        if prescription is not None and not prescription.items:
            messages.append("No medicine lines could be read from the prescription.")

        # [51] Stage 4: Medicine Resolution — Resolves each prescribed name to ingredients from the
        #     database; Gemini helps with unresolved names.
        items = prescription.items if prescription else []
        self.store.set_stage(job, "resolving", "running")
        resolve_items(items, self.resolver)
        self.llm.fill_item_ingredients(items, self.resolver, budget)
        if prescription is not None:
            prescription.llm_used = prescription.llm_used or any(i.resolution_source == "llm_verified" for i in items)
        resolved = sum(1 for i in items if i.ingredients)
        self.store.set_stage(job, "resolving", "done", detail=f"{resolved} of {len(items)} medicine(s) identified")

        # [52] Stage 5: Medicine Matching — Scores and assigns strips to prescription lines and counts
        #     the statuses.
        self.store.set_stage(job, "matching", "running")
        output = assign(strips, items, self.settings)
        counts = StatusCounts(
            matched=sum(1 for m in output.matches if m.status == "Matched"),
            needs_verification=sum(1 for m in output.matches if m.status == "Needs Verification"),
            unmatched=sum(1 for m in output.matches if m.status == "Unmatched"),
        )
        self.store.set_stage(
            job, "matching", "done",
            detail=f"{counts.matched} matched, {counts.needs_verification} to verify, {counts.unmatched} unmatched",
        )

        # [53] Stage 6: Report Generation — Builds the AnalysisResult, saves result.json and the three
        #     CSV reports.
        self.store.set_stage(job, "report", "running")
        if budget.used:
            messages.append(f"Gemini was consulted {budget.used} time(s); its suggestions were checked against the database.")
        elif self.llm.last_error:
            messages.append(f"AI fallback (Gemini) unavailable: {self.llm.last_error}")
        finished = utcnow()
        duration = round(time.perf_counter() - started, 2)
        result = AnalysisResult(
            id=job.id,
            created_at=job.created_at,
            finished_at=finished,
            duration_seconds=duration,
            prescription=prescription,
            strips=strips,
            matches=output.matches,
            item_statuses=output.item_statuses,
            counts=counts,
            messages=messages,
            llm_calls=budget.used,
            settings_snapshot={
                "weights": {
                    "ingredients": self.settings.weight_ingredients,
                    "name": self.settings.weight_name,
                    "strength": self.settings.weight_strength,
                    "dosage_form": self.settings.weight_form,
                },
                "min_candidate_score": self.settings.min_candidate_score,
                "match_threshold": self.settings.match_threshold,
                "ambiguity_margin": self.settings.ambiguity_margin,
                "strip_ocr_rotations": self.settings.strip_ocr_rotations,
                "llm_available": self.llm.available,
                "llm_model": self.llm.model,
            },
        )
        self.store.save_result(result)
        for kind in REPORT_KINDS:
            self.store.save_report(job.id, kind, build_csv(result, kind))
        self.store.set_stage(job, "report", "done")

        # [54] Job Completion — Marks the job completed with its counts and duration.
        job.state = "completed"
        job.finished_at = finished
        job.duration_seconds = duration
        job.counts = counts
        job.current_stage = None
        self.store.save(job)
        return result
