"""Gemini fallback with a fake client (no network, no API key needed)."""

from types import SimpleNamespace

import pytest

from app.services.llm_service import CallBudget, LLMService, MedicineNameProposal, MedicineNameProposals
from app.services.llm_service import verify_proposal


class FakeModels:
    """Mimics ``client.models.generate_content`` of the google-genai SDK."""

    def __init__(self, text=None, block_reason=None, error=None):
        self.text = text
        self.block_reason = block_reason
        self.error = error
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error:
            raise self.error
        return SimpleNamespace(
            text=self.text,
            prompt_feedback=SimpleNamespace(block_reason=self.block_reason) if self.block_reason else None,
            candidates=[SimpleNamespace(finish_reason="STOP")],
        )


def make_service(tmp_path, settings, **fake):
    models = FakeModels(**fake)
    local = settings.model_copy(update={"storage_dir": tmp_path})
    return LLMService(local, client=SimpleNamespace(models=models)), models


def proposals_json(*items):
    return MedicineNameProposals(items=list(items)).model_dump_json()


def test_request_uses_configured_model_and_json_schema(tmp_path, settings):
    reply = proposals_json(MedicineNameProposal(id="1", active_ingredients=["Pantoprazole"]))
    service, models = make_service(tmp_path, settings, text=reply)
    result = service.interpret_medicine_names([{"id": "1", "text": "Pantoprazoie", "context": ""}], CallBudget(2))
    assert result[0].active_ingredients == ["Pantoprazole"]
    call = models.calls[0]
    assert call["model"] == settings.gemini_model
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].response_json_schema == MedicineNameProposals.model_json_schema()
    assert "Never add an active ingredient" in call["config"].system_instruction


def test_results_are_cached_and_budget_is_respected(tmp_path, settings):
    service, models = make_service(tmp_path, settings, text=proposals_json())
    budget = CallBudget(1)
    service.interpret_medicine_names([{"id": "1", "text": "A", "context": ""}], budget)
    service.interpret_medicine_names([{"id": "1", "text": "A", "context": ""}], budget)  # cache hit
    assert len(models.calls) == 1
    assert service.interpret_medicine_names([{"id": "2", "text": "B", "context": ""}], budget) == []  # budget exhausted
    assert len(models.calls) == 1


def test_blocked_or_invalid_replies_return_nothing(tmp_path, settings):
    blocked, _ = make_service(tmp_path / "a", settings, text=None, block_reason="SAFETY")
    assert blocked.interpret_strip_texts([{"id": "s", "ocr_text": "x"}], CallBudget(1)) == []
    invalid, _ = make_service(tmp_path / "b", settings, text='{"not": "the schema"}')
    assert invalid.interpret_strip_texts([{"id": "s", "ocr_text": "x"}], CallBudget(1)) == []


def test_api_errors_are_reported_not_raised(tmp_path, settings):
    from google.genai import errors

    error = errors.ClientError(401, {"error": {"code": 401, "message": "API key not valid", "status": "UNAUTHENTICATED"}})
    service, _ = make_service(tmp_path, settings, error=error)
    assert service.interpret_medicine_names([{"id": "1", "text": "x", "context": ""}], CallBudget(1)) == []
    assert service.last_error == "Gemini API key was rejected."


def test_unavailable_without_key(tmp_path, settings):
    local = settings.model_copy(update={"storage_dir": tmp_path, "gemini_api_key": None})
    service = LLMService(local)
    assert not service.available
    assert service.interpret_medicine_names([{"id": "1", "text": "x", "context": ""}], CallBudget(1)) == []


@pytest.mark.parametrize(
    "proposal, text, accepted",
    [
        # ingredient visible in the text and in the database vocabulary -> accepted
        (MedicineNameProposal(id="1", active_ingredients=["Pantoprazole"]), "Pantoprazoie 40", ("pantoprazole",)),
        # invented ingredient not present in the text -> rejected
        (MedicineNameProposal(id="1", active_ingredients=["Lactobacillus"]), "Probiotic", None),
        # unknown "ingredient" not in the database -> rejected
        (MedicineNameProposal(id="1", active_ingredients=["Zorblaxin"]), "Zorblaxin 10", None),
        # brand visible in the text: composition comes from the database, not from the LLM
        (MedicineNameProposal(id="1", brand_name="Dolo 650", active_ingredients=["Ibuprofen"]), "DOLO-650 tablets", ("paracetamol",)),
    ],
)
def test_verification_rules(resolver, proposal, text, accepted):
    verified = verify_proposal(proposal, text, resolver, ingredient_threshold=75, brand_threshold=85)
    assert (verified[0] if verified else None) == accepted
