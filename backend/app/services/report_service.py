"""
File: backend/app/services/report_service.py

Purpose:
Builds the three CSV reports of an analysis and the summary statistics used by
the history and dashboard pages.

"""

from __future__ import annotations

import csv
import io

from app.models.schemas import AnalysisResult, AnalysisSummary, DashboardStats, JobStatus

# [183] Formatting Helpers — Report names and helpers that format lists and numbers for CSV cells.
REPORT_KINDS = ("mapping", "prescription", "candidates")


def _join(values) -> str:
    return "; ".join(str(v) for v in values if v not in (None, ""))


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if value != int(value) else str(int(value))
    return str(value)


# [184] Mapping CSV — One row per strip: status, confidence, prescribed vs strip fields, scores,
#     reasons.
def mapping_rows(result: AnalysisResult) -> tuple[list[str], list[list[str]]]:
    header = [
        "strip_image", "status", "confidence", "confidence_label", "record_number", "prescribed_medicine",
        "prescribed_ingredients", "prescribed_strength", "prescribed_form", "frequency", "duration", "instructions",
        "strip_ingredients", "strip_strengths", "strip_form", "strip_brand",
        "score_total", "score_ingredients", "score_name", "score_strength", "score_form", "reasons",
    ]
    rows = []
    for m in result.matches:
        rows.append([
            m.image_name, m.status, _fmt(m.confidence), m.confidence_label, _fmt(m.record_number),
            m.prescription_medicine or "", _join(m.prescription_ingredients), m.prescription_strength or "",
            m.prescription_dosage_form or "", m.prescription_frequency or "", m.prescription_duration or "",
            m.prescription_instructions or "", _join(m.strip_ingredients), _join(m.strip_strengths),
            m.strip_dosage_form or "", m.strip_brand or "", _fmt(m.scores.total), _fmt(m.scores.ingredients),
            _fmt(m.scores.name), _fmt(m.scores.strength), _fmt(m.scores.dosage_form), _join(m.reasons),
        ])
    return header, rows


# [185] Prescription CSV — One row per prescription line: ingredients, resolution, schedule and match
#     status.
def prescription_rows(result: AnalysisResult) -> tuple[list[str], list[list[str]]]:
    header = [
        "record_number", "medicine_name", "ingredients", "resolution_source", "verified_in_database",
        "strength", "dosage_form", "dose_pattern", "frequency", "duration", "instructions",
        "match_status", "matched_strips", "notes",
    ]
    status_by_record = {s.record_number: s for s in result.item_statuses}
    rows = []
    for item in result.prescription.items if result.prescription else []:
        status = status_by_record.get(item.record_number)
        rows.append([
            str(item.record_number), item.medicine_name, _join(item.ingredients), item.resolution_source,
            "yes" if item.resolution_verified else "no", item.strength_text or _join(item.strengths),
            item.dosage_form or "", item.dose_pattern_meaning or item.dose_pattern or "",
            item.frequency_meaning or item.frequency or "", item.duration or "", item.instructions or "",
            status.status if status else "", _join(status.matched_strips) if status else "",
            _join(status.notes if status else item.notes),
        ])
    return header, rows


# [186] Candidates CSV — One row per strip x line pair with every score and verdict.
def candidate_rows(result: AnalysisResult) -> tuple[list[str], list[list[str]]]:
    header = [
        "strip_image", "record_number", "medicine_name", "compatible", "rejection_reason", "ingredient_relation",
        "strength_verdict", "form_verdict", "score_total", "score_ingredients", "score_name", "score_strength",
        "score_form",
    ]
    rows = []
    for m in result.matches:
        for c in m.candidates:
            rows.append([
                m.image_name, str(c.record_number), c.medicine_name, "yes" if c.compatible else "no",
                c.rejection_reason or "", c.ingredient_relation, c.strength_verdict, c.form_verdict,
                _fmt(c.scores.total), _fmt(c.scores.ingredients), _fmt(c.scores.name),
                _fmt(c.scores.strength), _fmt(c.scores.dosage_form),
            ])
    return header, rows


# [187] CSV Writer — Writes the chosen report's header and rows to CSV text.
def build_csv(result: AnalysisResult, kind: str) -> str:
    builders = {"mapping": mapping_rows, "prescription": prescription_rows, "candidates": candidate_rows}
    header, rows = builders[kind](result)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


# ===================================================== history and dashboard
# [188] History Summary — Short form of a job for the history list.
def summarize(job: JobStatus) -> AnalysisSummary:
    """Short form of a job for the history list."""
    return AnalysisSummary(
        id=job.id, state=job.state, created_at=job.created_at, finished_at=job.finished_at,
        prescription_name=job.prescription_name, strip_count=len(job.strip_names), counts=job.counts,
        error=job.error, duration_seconds=job.duration_seconds,
    )


# [189] Dashboard Statistics — Totals over all analyses plus the five most recent.
def dashboard_stats(jobs: list[JobStatus]) -> DashboardStats:
    """Totals over all analyses (``jobs`` newest first)."""
    completed = [j for j in jobs if j.state == "completed"]
    durations = [j.duration_seconds for j in completed if j.duration_seconds is not None]
    return DashboardStats(
        total_analyses=len(jobs),
        completed_analyses=len(completed),
        failed_analyses=sum(1 for j in jobs if j.state == "failed"),
        running_analyses=sum(1 for j in jobs if j.state in {"queued", "running"}),
        strips_processed=sum(len(j.strip_names) for j in completed),
        matched=sum(j.counts.matched for j in completed if j.counts),
        needs_verification=sum(j.counts.needs_verification for j in completed if j.counts),
        unmatched=sum(j.counts.unmatched for j in completed if j.counts),
        average_duration_seconds=round(sum(durations) / len(durations), 1) if durations else None,
        recent=[summarize(j) for j in jobs[:5]],
    )
