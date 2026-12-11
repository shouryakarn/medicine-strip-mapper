"""API endpoints end to end with a fake OCR engine and a PDF prescription."""

from __future__ import annotations

import csv
import io
import time
from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient

from app.dependencies import build_container
from app.main import create_app
from app.services.llm_service import LLMService
from tests.conftest import text_image, text_pdf
from tests.test_strip_service import FakeEngine


class NamedFakeEngine(FakeEngine):
    """Returns OCR text depending on which strip image is being read."""

    def __init__(self, texts_by_file):
        super().__init__({})
        self.texts_by_file = texts_by_file
        self.current = ""

    def orient(self, path):
        self.current = path.name
        return super().orient(path)

    def read_rotation(self, image, angle):
        for key, text in self.texts_by_file.items():
            if key in self.current:
                return (text if angle == 0 else ""), 3
        return "", 0


@pytest.fixture()
def client(tmp_path, settings, repo):
    local = settings.model_copy(update={"storage_dir": tmp_path / "storage", "gemini_api_key": None})
    local.runs_dir.mkdir(parents=True)
    local.cache_dir.mkdir(parents=True)
    engine = NamedFakeEngine(
        {
            "azi": "Azithromycin Tablets IP 500 mg 3 tablets",
            "pan": "Pantoprazole Gastro-resistant Tablets IP 40 mg",
            "ros": "Rosuvastatin Tablets IP 10 mg",
        }
    )

    @asynccontextmanager
    async def lifespan(app):
        container = build_container(local, repo, engine, LLMService(local), "test")
        app.state.container = container
        yield
        container.analysis.shutdown()

    with TestClient(create_app(lifespan)) as test_client:
        yield test_client


def _wait(client, job_id, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/analyses/{job_id}").json()
        if job["state"] in {"completed", "failed"}:
            return job
        time.sleep(0.2)
    raise AssertionError("analysis did not finish")


def _files(tmp_path):
    rx = text_pdf(tmp_path / "rx.pdf", ["Rx", "1. Tab Azithromycin 500 mg OD x 3 days", "2. Tab Pantoprazole 40 mg OD x 5 days"])
    strips = [text_image(tmp_path / f"{n}.png", [n]) for n in ("azi", "pan", "ros")]
    return rx, strips


def test_health(client):
    body = client.get("/api/health").json()
    assert body["medicine_database"]["products"] > 100000
    assert body["llm_configured"] is False


def test_full_analysis_flow(client, tmp_path):
    rx, strips = _files(tmp_path)
    files = [("prescription", ("rx.pdf", rx.read_bytes(), "application/pdf"))]
    files += [("strips", (p.name, p.read_bytes(), "image/png")) for p in strips]
    response = client.post("/api/analyses", files=files)
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]

    job = _wait(client, job_id)
    assert job["state"] == "completed", job
    assert all(stage["state"] == "done" for stage in job["stages"])

    result = client.get(f"/api/analyses/{job_id}/result").json()
    status = {m["image_name"]: m for m in result["matches"]}
    assert status["azi.png"]["status"] == "Matched"
    assert status["pan.png"]["status"] == "Matched"
    assert status["ros.png"]["status"] == "Unmatched"  # not forced onto a prescription line
    assert result["counts"] == {"matched": 2, "needs_verification": 0, "unmatched": 1}

    report = client.get(f"/api/analyses/{job_id}/report.csv", params={"kind": "mapping"})
    assert report.status_code == 200
    rows = list(csv.DictReader(io.StringIO(report.text)))
    assert {r["strip_image"] for r in rows} == {"azi.png", "pan.png", "ros.png"}
    assert client.get(f"/api/analyses/{job_id}/report.csv", params={"kind": "prescription"}).status_code == 200
    assert client.get(f"/api/analyses/{job_id}/report.csv", params={"kind": "candidates"}).status_code == 200

    stored = client.get(f"/api/analyses/{job_id}").json()["strip_files"][0]
    assert client.get(f"/api/analyses/{job_id}/files/{stored}").status_code == 200

    history = client.get("/api/analyses").json()
    assert history[0]["id"] == job_id
    dashboard = client.get("/api/dashboard").json()
    assert dashboard["completed_analyses"] == 1 and dashboard["matched"] == 2


def test_upload_validation(client, tmp_path):
    rx, strips = _files(tmp_path)
    bad_type = client.post(
        "/api/analyses",
        files=[("prescription", ("rx.pdf", rx.read_bytes(), "application/pdf")), ("strips", ("notes.txt", b"hello", "text/plain"))],
    )
    assert bad_type.status_code == 422
    assert bad_type.json()["error"]["code"] == "invalid_upload"

    fake_image = client.post(
        "/api/analyses",
        files=[("prescription", ("rx.pdf", rx.read_bytes(), "application/pdf")), ("strips", ("x.png", b"not an image", "image/png"))],
    )
    assert fake_image.status_code == 422

    fake_pdf = client.post(
        "/api/analyses",
        files=[("prescription", ("rx.pdf", b"garbage", "application/pdf")), ("strips", (strips[0].name, strips[0].read_bytes(), "image/png"))],
    )
    assert fake_pdf.status_code == 422


def test_unknown_and_malicious_ids(client):
    assert client.get("/api/analyses/20990101-000000-deadbeef").status_code == 404
    assert client.get("/api/analyses/..%2F..%2Fetc").status_code == 404
    assert client.get("/api/analyses/abc/result").status_code == 404
