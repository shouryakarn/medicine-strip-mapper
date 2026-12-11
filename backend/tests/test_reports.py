import csv
import io
from datetime import datetime, timezone

from app.models.schemas import AnalysisResult, StatusCounts
from app.models.schemas import PrescriptionResult
from app.services.matching_service import assign
from app.services.report_service import build_csv
from tests.conftest import make_item, make_strip


def _result(settings):
    strips = [make_strip("azi.png", ["azithromycin"], strengths=["500 mg"]), make_strip("ros.png", ["rosuvastatin"])]
    items = [make_item(1, "Azithromycin", ["azithromycin"], strength="500 mg")]
    out = assign(strips, items, settings)
    now = datetime.now(timezone.utc)
    return AnalysisResult(
        id="20260101-000000-abcdef12", created_at=now, finished_at=now, duration_seconds=1.0,
        prescription=PrescriptionResult(source_file="rx.pdf", input_type="pdf_text", items=items),
        strips=strips, matches=out.matches, item_statuses=out.item_statuses,
        counts=StatusCounts(matched=1, unmatched=1),
    )


def test_mapping_csv(settings):
    rows = list(csv.DictReader(io.StringIO(build_csv(_result(settings), "mapping"))))
    by_image = {r["strip_image"]: r for r in rows}
    assert by_image["azi.png"]["status"] == "Matched"
    assert by_image["azi.png"]["prescribed_medicine"] == "Azithromycin"
    assert by_image["ros.png"]["status"] == "Unmatched"
    assert by_image["ros.png"]["record_number"] == ""
    assert by_image["ros.png"]["reasons"]


def test_prescription_and_candidate_csv(settings):
    result = _result(settings)
    rx_rows = list(csv.DictReader(io.StringIO(build_csv(result, "prescription"))))
    assert rx_rows[0]["match_status"] == "Matched" and rx_rows[0]["verified_in_database"] == "yes"
    cand_rows = list(csv.DictReader(io.StringIO(build_csv(result, "candidates"))))
    assert len(cand_rows) == 2  # 2 strips x 1 item
    assert {r["compatible"] for r in cand_rows} == {"yes", "no"}
