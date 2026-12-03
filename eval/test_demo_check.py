from eval.demo_check import REFUSAL, UNVERIFIED, VALIDATED, check_counting, check_grounding, check_refused, check_yes_no


def answer(tool, value, *summaries, status="answered", text=""):
    return {"status": status, "text": text, "primary": {"tool": tool, "value": value,
            "evidence": [{"summary": s} for s in summaries]}}


def passed(checks):
    return all(ok for _, ok, _ in checks)


def test_counting_needs_route_format_and_label():
    good = answer("qwen-counting-v2", {"answer": "3 (ship)"}, {"type": "counting", "domain": VALIDATED})
    assert passed(check_counting(good, VALIDATED))
    assert not passed(check_counting(good, UNVERIFIED))
    assert not passed(check_counting(answer("qwen2.5vl-3b", {"answer": "3"}), VALIDATED))


def test_grounding_box_must_be_inside_and_ordered():
    def grounded(box):
        return answer("qwen-grounding-v1", {}, {"type": "grounding", "domain": UNVERIFIED},
                      {"boxes": [{"coordinates": box}]})
    assert passed(check_grounding(grounded([0.1, 0.2, 0.3, 0.4])))
    assert not passed(check_grounding(grounded([0.1, 0.2, 1.3, 0.4])))
    assert not passed(check_grounding(grounded([0.3, 0.2, 0.1, 0.4])))


def test_yes_no_format_and_refusal():
    assert passed(check_yes_no(answer("qwen2.5vl-3b", {"answer": "Yes, 1"})))
    assert passed(check_yes_no(answer("qwen2.5vl-3b", {"answer": "No"})))
    assert not passed(check_yes_no(answer("qwen2.5vl-3b", {"answer": "1"})))
    assert passed(check_refused({"status": "refused", "text": REFUSAL, "primary": None}))
    assert not passed(check_refused({"status": "refused", "text": "Cannot answer: tool_error.", "primary": None}))
