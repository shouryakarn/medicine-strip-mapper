"""
File: backend/app/routers/analysis.py

Purpose:
HTTP endpoints for analyses: upload files, poll job status, fetch results,
download CSV reports and serve images. Routers only translate HTTP; the work is
done by services.

"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from fastapi.responses import FileResponse, Response

from app.core.exceptions import ConflictError, NotFoundError
from app.dependencies import AppContainer, get_container
from app.models.schemas import AnalysisResult, AnalysisSummary, JobStatus
from app.services.report_service import summarize

# [35] Router Setup — Groups the endpoints under /api/analyses; media types used when serving files.
router = APIRouter(prefix="/api/analyses", tags=["analyses"])

IMAGE_MEDIA_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
    ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff", ".avif": "image/avif",
    ".pdf": "application/pdf",
}


# [36] File Upload Endpoint — Receives the prescription and strip files, reads their bytes and calls
#     AnalysisService.start(); returns 202 with the new job.
@router.post("", response_model=JobStatus, status_code=status.HTTP_202_ACCEPTED)
async def create_analysis(
    prescription: UploadFile = File(..., description="Prescription PDF or image"),
    strips: list[UploadFile] = File(..., description="Medicine strip images"),
    container: AppContainer = Depends(get_container),
) -> JobStatus:
    """Start an analysis. It runs in the background; poll ``GET /api/analyses/{id}``."""
    prescription_data = await prescription.read()
    strip_files = [(upload.filename or "strip", await upload.read()) for upload in strips]
    return container.analysis.start(prescription.filename or "prescription", prescription_data, strip_files)


# [37] History Endpoint — Lists past analyses, newest first, as short summaries.
@router.get("", response_model=list[AnalysisSummary])
def list_analyses(
    limit: int = Query(100, ge=1, le=1000),
    container: AppContainer = Depends(get_container),
) -> list[AnalysisSummary]:
    return [summarize(job) for job in container.store.list()[:limit]]


# [38] Job Status Endpoint — Returns the job with per-stage progress; the Processing page polls it.
@router.get("/{analysis_id}", response_model=JobStatus)
def get_analysis(analysis_id: str, container: AppContainer = Depends(get_container)) -> JobStatus:
    return container.store.get(analysis_id)


# [39] Result Retrieval — Returns the final AnalysisResult; 409 while the job is running or if it
#     failed.
@router.get("/{analysis_id}/result", response_model=AnalysisResult)
def get_result(analysis_id: str, container: AppContainer = Depends(get_container)) -> AnalysisResult:
    job = container.store.get(analysis_id)
    result = container.store.get_result(analysis_id)
    if result is None:
        if job.state == "failed":
            raise ConflictError(job.error or "The analysis failed.", details={"state": job.state})
        raise ConflictError("The analysis is still running.", details={"state": job.state})
    return result


# [40] CSV Report Download — Sends the mapping, prescription or candidates CSV as a file download.
@router.get("/{analysis_id}/report.csv")
def download_report(
    analysis_id: str,
    kind: Literal["mapping", "prescription", "candidates"] = Query("mapping"),
    container: AppContainer = Depends(get_container),
) -> Response:
    container.store.get(analysis_id)
    path = container.store.report_path(analysis_id, kind)
    if not path.exists():
        raise NotFoundError("The report is not available (the analysis may still be running).")
    return Response(
        content=path.read_bytes(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{analysis_id}_{kind}.csv"'},
    )


# [41] File Serving — Serves uploaded and oriented images of one analysis; rejects path-like names.
@router.get("/{analysis_id}/files/{file_name}")
def get_file(analysis_id: str, file_name: str, container: AppContainer = Depends(get_container)) -> FileResponse:
    """Serve an uploaded strip/prescription or an oriented strip image of this analysis."""
    store = container.store
    store.get(analysis_id)
    if "/" in file_name or "\\" in file_name or file_name.startswith("."):
        raise NotFoundError("File not found.")
    for folder in (store.strips_dir(analysis_id), store.prescription_dir(analysis_id), store.work_dir(analysis_id)):
        path = folder / file_name
        if path.is_file():
            media_type = IMAGE_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
            return FileResponse(path, media_type=media_type)
    raise NotFoundError("File not found.")
