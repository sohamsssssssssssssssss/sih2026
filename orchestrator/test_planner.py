"""Deterministic request-planner tests; no model execution is required."""

from dataclasses import FrozenInstanceError
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.usefixtures("ready_providers")

from orchestrator.capabilities import (
    CHANGE_VQA,
    GROUNDING,
    OPTICAL_SAR,
    SINGLE_IMAGE_VQA,
    UnknownCapability,
)
from orchestrator import planner
from orchestrator.planner import (
    PLANNER_VERSION,
    TEMPORAL_LOCALIZATION_RULE_ID,
    InvalidPlanRequest,
    PlanRequest,
    plan_request,
)
from orchestrator.question import ParsedQuestion


def plan(
    question: str,
    *,
    scenes: tuple[str, ...] = ("scene_a",),
    sensor: str | None = None,
    capability: str | None = None,
):
    return plan_request(
        PlanRequest(
            question=question,
            scene_ids=scenes,
            sensor=sensor,
            requested_capability=capability,
        )
    )


@pytest.mark.parametrize(
    "question",
    [
        "Is there a building in this image?",
        "Describe what is visible.",
        "Is flooding visible?",
    ],
)
def test_ordinary_questions_default_to_single_image_vqa(question: str) -> None:
    result = plan(question)
    assert result.selected_capability == SINGLE_IMAGE_VQA
    assert result.rule_id == "default_single_image_vqa"
    assert result.executable is True
    assert result.required_inputs == ("single_scene",)


@pytest.mark.parametrize(
    "question",
    [
        "Where is the building?",
        "Locate the road.",
        "Highlight flooding.",
        "Give me the bounding box of the bridge.",
        "Find and localize the runway.",
        "Are buildings concentrated in the north?",
    ],
)
def test_localization_questions_select_grounding(question: str) -> None:
    result = plan(question)
    assert result.selected_capability == GROUNDING
    assert result.rule_id == "grounding_spatial_localization"
    assert result.provider_available is True
    assert result.provider == "grounding-dino-swint"
    assert result.executable is True


@pytest.mark.parametrize(
    "question",
    [
        "What changed between these images?",
        "Has built-up area increased?",
        "Compare the before-and-after images.",
        "Did flooding expand?",
        "What changed from 2025 to 2026?",
        "Has the image changed color?",
    ],
)
def test_temporal_questions_select_change_vqa(question: str) -> None:
    result = plan(question)
    assert result.selected_capability == CHANGE_VQA
    assert result.rule_id == "change_temporal_compare"
    assert result.missing_inputs == ("second_scene",)
    assert result.provider_available is False
    assert "T18" in result.unavailable_reason
    assert result.provider == "change-deterministic"
    assert result.executable is False


@pytest.mark.parametrize(
    "question",
    [
        "Compare the optical and SAR images.",
        "Analyze Sentinel-1 and Sentinel-2 together.",
        "What does SAR show that the optical image misses?",
        "Use SAR/optical imagery together.",
    ],
)
def test_cross_modal_questions_select_optical_sar(question: str) -> None:
    result = plan(question)
    assert result.selected_capability == OPTICAL_SAR
    assert result.rule_id == "optical_sar_cross_modal"
    assert result.required_inputs == ("optical_scene", "sar_scene")
    assert result.missing_inputs == ("second_scene",)


def test_change_precedes_grounding_for_mixed_intent() -> None:
    result = plan(
        "Where did flooding increase between these two scenes?",
        scenes=("scene_a", "scene_b"),
    )
    assert result.selected_capability == CHANGE_VQA
    assert result.executable is False
    assert result.unavailable_reason == (
        "Multi-step change-to-grounding execution is not implemented."
    )


@pytest.mark.parametrize(
    ("capability", "question"),
    [
        (GROUNDING, "Is there a building?"),
        (SINGLE_IMAGE_VQA, "Where is the building?"),
    ],
)
def test_explicit_capability_overrides_inferred_intent(
    capability: str, question: str
) -> None:
    result = plan(question, capability=capability)
    assert result.selected_capability == capability
    assert result.requested_capability == capability
    assert result.rule_id == "explicit_capability"


def test_unknown_explicit_capability_fails() -> None:
    with pytest.raises(UnknownCapability):
        plan("Question", capability="time_travel")


def test_blank_question_fails() -> None:
    with pytest.raises(InvalidPlanRequest):
        plan("  \n ")


def test_pair_capabilities_report_missing_second_scene() -> None:
    for capability in (CHANGE_VQA, OPTICAL_SAR):
        result = plan("Question", capability=capability)
        assert result.missing_inputs == ("second_scene",)
        assert result.provider_available is (capability == OPTICAL_SAR)


def test_pair_capability_with_two_scenes_has_no_missing_inputs() -> None:
    result = plan(
        "What changed?",
        scenes=("scene_a", "scene_b"),
        capability=CHANGE_VQA,
    )
    assert result.missing_inputs == ()
    assert result.executable is False


def test_no_scene_is_reported_as_missing() -> None:
    result = plan("Is water visible?", scenes=())
    assert result.missing_inputs == ("scene",)
    assert result.executable is False


def test_sar_sensor_does_not_claim_single_image_ai_support() -> None:
    result = plan("Is water visible?", sensor="Sentinel-1")
    assert result.selected_capability == SINGLE_IMAGE_VQA
    assert result.provider_available is True
    assert result.executable is False
    assert result.unavailable_reason == (
        "Single-image SAR interpretation is not currently supported."
    )


def test_plain_sar_word_does_not_select_cross_modal_capability() -> None:
    result = plan("Is SAR visible in this screenshot?")
    assert result.selected_capability == SINGLE_IMAGE_VQA
    assert result.executable is True


@pytest.mark.parametrize(
    "question",
    [
        "Whereas roads are visible, is there water?",
        "Is there a change of land-cover type visible in this single image?",
        "Is this a radar-shaped object?",
        "Does the image show a bounding box already drawn?",
        "Is this before sunset?",
        "Is the north area more urban?",
        "Is it somewhere near water?",
    ],
)
def test_false_positive_phrases_remain_vqa(question: str) -> None:
    assert plan(question).selected_capability == SINGLE_IMAGE_VQA


def test_normalization_is_case_punctuation_and_whitespace_insensitive() -> None:
    expected = plan("Where is the building?")
    actual = plan("  WHERE---is the building!!!  ")
    assert actual == expected


def test_plan_has_stable_audit_metadata_and_reason() -> None:
    result = plan("Where is the building?")
    assert result.planner_version == PLANNER_VERSION
    assert result.rule_id == "grounding_spatial_localization"
    assert result.reason == "The request asks for spatial localization."


def test_planning_is_deterministic_and_immutable() -> None:
    request = PlanRequest("Is water visible?", ("scene_a",))
    first = plan_request(request)
    assert first == plan_request(request)
    with pytest.raises(FrozenInstanceError):
        first.provider = "forged"  # type: ignore[misc]
    assert isinstance(first.required_inputs, tuple)


def test_planning_invokes_no_model_and_writes_no_trace() -> None:
    with (
        patch(
            "models.qwen_vl.model.QwenVLModel.infer",
            side_effect=AssertionError("model must not run"),
        ) as infer,
        patch(
            "orchestrator.trace.append_record",
            side_effect=AssertionError("trace must not be written"),
        ) as append,
    ):
        result = plan("Is water visible?")
    assert result.executable is True
    infer.assert_not_called()
    append.assert_not_called()


DEMO_QUESTION = (
    "Which villages near Patna flooded on 20 Aug 2024 that weren't flooded on 1 Aug?"
)


def test_planner_version_marks_parsed_routing() -> None:
    assert PLANNER_VERSION == "phase3-parsed-v1"


@pytest.mark.parametrize(
    "question",
    ["Find all aircraft", "Show the ships", "Detect oil spills in this radar image"],
)
def test_documented_keyword_misroutes_now_select_grounding(question: str) -> None:
    result = plan(question)
    assert result.selected_capability == GROUNDING
    assert result.rule_id == "parsed_locate"
    assert result.executable is True


def test_demo_flood_question_selects_change_vqa() -> None:
    result = plan(DEMO_QUESTION, scenes=("before", "after"))
    assert result.selected_capability == CHANGE_VQA
    assert result.rule_id == "parsed_flood_change"
    assert result.missing_inputs == ()
    assert result.executable is False


def test_parse_that_agrees_with_keyword_rules_keeps_their_rule_id() -> None:
    assert plan("Did flooding expand?").rule_id == "change_temporal_compare"
    assert plan("Highlight flooding.").rule_id == "grounding_spatial_localization"


def test_flood_question_over_sar_pair_replaces_unimplemented_chain() -> None:
    result = plan(
        "Where did flooding increase between these two scenes?",
        scenes=("scene_a", "scene_b"),
        sensor="Sentinel-1",
    )
    assert result.selected_capability == CHANGE_VQA
    assert result.rule_id == "parsed_flood_change"
    assert "T18" in result.unavailable_reason
    assert result.executable is False


@pytest.mark.parametrize(
    ("question", "scenes", "sensor"),
    [
        ("Where did flooding increase between these two scenes?", ("a", "b"), None),
        ("Where did flooding increase between these two scenes?", ("a", "b"), "LoveDA"),
        ("Where did flooding increase?", ("a",), "Sentinel-1"),
        ("Where has the forest decreased?", ("a", "b"), "SAR"),
    ],
)
def test_combined_rule_holds_unless_flood_question_over_sar_pair(
    question: str, scenes: tuple[str, ...], sensor: str | None
) -> None:
    result = plan(question, scenes=scenes, sensor=sensor)
    assert result.rule_id == TEMPORAL_LOCALIZATION_RULE_ID
    assert result.executable is False


def test_unknown_parse_falls_back_to_keyword_rules(monkeypatch) -> None:
    unknown = ParsedQuestion("", "unknown", None, None, None, (), ())
    monkeypatch.setattr(planner, "parse_question", lambda _: unknown)
    assert plan("Find all aircraft").rule_id == "default_single_image_vqa"
    assert plan("Where is the building?").rule_id == "grounding_spatial_localization"


def test_explicit_capability_does_not_parse(monkeypatch) -> None:
    def refuse(_: str) -> ParsedQuestion:
        raise AssertionError("explicit capability must not be parsed")

    monkeypatch.setattr(planner, "parse_question", refuse)
    result = plan("Find all aircraft", capability=SINGLE_IMAGE_VQA)
    assert result.rule_id == "explicit_capability"


def test_counting_plan_uses_adapter_even_with_grounding_selected(monkeypatch):
    from core.counting import COUNTING_TOOL, COUNT_UNSUPPORTED_CLASS
    from models.base import ModelReadiness
    from models.counting import CountingModel

    monkeypatch.setattr(CountingModel, "readiness", lambda _: ModelReadiness(True))
    count = plan_request(PlanRequest("How many airplanes are visible?", ("scene",), requested_capability="grounding"))
    assert (count.selected_capability, count.provider, count.executable) == ("counting", COUNTING_TOOL, True)
    unknown = plan_request(PlanRequest("How many trees and ships are there?", ("scene",)))
    assert not unknown.executable and unknown.unavailable_reason == COUNT_UNSUPPORTED_CLASS
    pair = plan_request(PlanRequest("How many ships?", ("before", "after")))
    assert not pair.executable and pair.selected_capability == "counting"
    temporal = plan_request(PlanRequest("How many ships appeared after the storm?", ("scene",), requested_capability="grounding"))
    assert not temporal.executable and temporal.selected_capability == "counting"
