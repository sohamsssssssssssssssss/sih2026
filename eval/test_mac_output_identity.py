from eval.mac_output_identity import differences


def recording(box="(0.1, 0.2, 0.3, 0.4)", count="3"):
    return {"grounding": {"g1": box}, "counting": {"c1": count}, "soak": {"q": {"answer": "Yes, 1"}}}


def test_identical_recordings_have_no_differences():
    assert differences(recording(), recording()) == []


def test_any_changed_or_missing_reply_is_reported():
    after = recording(count="4")
    after["grounding"]["g2"] = "extra"
    assert differences(recording(), after) == [
        {"section": "grounding", "key": "g2", "before": None, "after": "extra"},
        {"section": "counting", "key": "c1", "before": "3", "after": "4"},
    ]
