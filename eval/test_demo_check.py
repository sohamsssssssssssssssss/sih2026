from eval.demo_check import (LOW_CONFIDENCE, REFUSAL, UNVERIFIED, VALIDATED, check_counting, check_declared, check_grounding,
                              check_refused, check_yes_no)


def answer(tool, value, *summaries, status="answered", text=""):
    return {"status": status, "text": text, "primary": {"tool": tool, "value": value,
            "evidence": [{"summary": s} for s in summaries]}}


def passed(checks):
    return all(ok is not False for _, ok, _ in checks)  # None = recorded only, as in demo_check.report


def test_counting_needs_route_format_label_and_status():
    good = answer("qwen-counting-v2", {"answer": "3 (ship)"}, {"type": "counting", "domain": VALIDATED}, status="checks_not_run")
    assert passed(check_counting(good, VALIDATED))
    assert not passed(check_counting(good, UNVERIFIED))
    assert not passed(check_counting({**good, "status": "low_confidence"}, VALIDATED))
    unverified = answer("qwen-counting-v2", {"answer": "0 (vehicle)"}, {"type": "counting", "domain": UNVERIFIED},
                        status="low_confidence")
    assert passed(check_counting(unverified, UNVERIFIED))
    assert not passed(check_counting({**unverified, "status": "checks_not_run"}, UNVERIFIED))  # never more certain
    assert not passed(check_counting(answer("qwen2.5vl-3b", {"answer": "3"}), VALIDATED))


def test_grounding_box_must_be_inside_and_ordered():
    def grounded(box):
        return answer("qwen-grounding-v1", {}, {"type": "grounding", "domain": UNVERIFIED},
                      {"boxes": [{"coordinates": box}]}, status="low_confidence")
    assert passed(check_grounding(grounded([0.1, 0.2, 0.3, 0.4])))
    assert not passed(check_grounding(grounded([0.1, 0.2, 1.3, 0.4])))
    assert not passed(check_grounding(grounded([0.3, 0.2, 0.1, 0.4])))


BASE_LABEL = {"type": "vqa", "domain": UNVERIFIED}


def test_yes_no_format_and_refusal():
    assert passed(check_yes_no(answer("qwen2.5vl-3b", {"answer": "Yes, 1"}, BASE_LABEL, status="low_confidence")))
    assert passed(check_yes_no(answer("qwen2.5vl-3b", {"answer": "No"}, BASE_LABEL, status="low_confidence")))
    assert not passed(check_yes_no(answer("qwen2.5vl-3b", {"answer": "1"}, BASE_LABEL, status="low_confidence")))
    assert not passed(check_yes_no(answer("qwen2.5vl-3b", {"answer": "No"}, BASE_LABEL, status="checks_not_run")))
    assert passed(check_refused({"status": "refused", "text": REFUSAL, "primary": None}))
    assert not passed(check_refused({"status": "refused", "text": "Cannot answer: tool_error.", "primary": None}))


def test_base_qwen_vqa_must_carry_the_unverified_label():
    assert not passed(check_yes_no(answer("qwen2.5vl-3b", {"answer": "Yes, 1"}, status="low_confidence")))
    assert not passed(check_yes_no(answer("qwen2.5vl-3b", {"answer": "Yes, 1"}, {"type": "vqa", "domain": VALIDATED},
                                          status="low_confidence")))
    assert passed(check_yes_no(answer("vqa_b13_mlx", {"answer": "Yes, 1"}, {"label": "experimental"},
                                      status="low_confidence")))  # B13 unchanged


def test_declared_aerial_count_abstained_or_answered_must_carry_a_label():
    label = {"type": "counting", "domain": VALIDATED, "outcome": "abstained"}
    abstained = {"status": "abstained_low_confidence", "text": LOW_CONFIDENCE, "primary": None,
                 "evidence": [{"summary": {"rule": "gate"}}, {"summary": label}]}
    checks = check_declared(abstained)
    assert passed(checks) and dict((name, seen) for name, _, seen in checks)["label present"] == VALIDATED
    assert not passed(check_declared({**abstained, "evidence": [{"summary": {"rule": "gate"}}]}))
    assert not passed(check_declared({**abstained, "text": "3 (vehicle)"}))
    assert passed(check_declared(answer("qwen-counting-v2", {"answer": "0 (vehicle)"}, {"type": "counting", "domain": VALIDATED},
                                        status="checks_not_run")))
    assert not passed(check_declared(answer("qwen-counting-v2", {"answer": "0 (vehicle)"})))


def test_demo_check_marks_its_questions_in_the_trace(monkeypatch):
    from eval.demo_check import Client
    sent = []
    monkeypatch.setattr(Client, "call", lambda self, path, body=None, headers=None, timeout=600: sent.append(headers) or {})
    Client("http://127.0.0.1:8000").ask("upload_" + "0" * 32, "Is there a ship?")
    assert sent == [{"Content-Type": "application/json", "X-SatQuery-Source": "demo-check"}]
