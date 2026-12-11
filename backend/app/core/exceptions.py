"""
File: backend/app/core/exceptions.py

Purpose:
Application error types and the handlers that turn them into consistent JSON
error responses.

"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


# [16] Application Error Types — Base error with an HTTP status and code; subclasses for invalid uploads
#     (422), not found (404) and conflicts (409).
class AppError(Exception):
    """Base error with an HTTP status and a user-facing message."""

    status_code = 400
    code = "bad_request"

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class UploadValidationError(AppError):
    status_code = 422
    code = "invalid_upload"


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


# [17] Prescription Unreadable Error — Raised inside the background analysis; its message is stored on
#     the result, not sent as HTTP.
class PrescriptionUnreadableError(Exception):
    """The prescription could not be read. Raised during a background analysis:
    the message is recorded on the result and shown to the user, not returned
    as an HTTP error."""


# [18] Exception Handlers — Converts errors into {"error": {code, message, details}}; unexpected errors
#     become 500.
def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message, "details": exc.details}},
        )

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "Unexpected server error.", "details": {}}},
        )
