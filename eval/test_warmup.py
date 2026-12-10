from eval import warmup


def test_fails_cleanly_when_the_backend_is_down(capsys):
    assert warmup.main(["--api", "http://127.0.0.1:9"]) == 2  # nothing listens on port 9
    out = capsys.readouterr().out
    assert out.startswith("NOT WARM: backend not reachable at http://127.0.0.1:9") and "WARM\n" not in out


def fake_backend(monkeypatch, statuses):
    sent = []
    monkeypatch.setattr(warmup.urllib.request, "urlopen", lambda *a, **k: type("R", (), {"close": lambda self: None})())
    monkeypatch.setattr(warmup.Client, "upload", lambda self, path, modality: "upload_" + "0" * 32)

    def call(self, path, body=None, headers=None, timeout=600):
        sent.append(headers)
        return {"status": statuses[len(sent) - 1], "primary": {"tool": "t"}, "text": "x"}
    monkeypatch.setattr(warmup.Client, "call", call)
    return sent


def test_every_warmup_question_is_marked_and_all_three_paths_must_answer(monkeypatch, capsys):
    sent = fake_backend(monkeypatch, ["answered", "low_confidence", "abstained_low_confidence"])
    assert warmup.main([]) == 0
    assert capsys.readouterr().out.rstrip().endswith("WARM")
    assert len(sent) == 3 and all(h["X-SatQuery-Source"] == "warmup" for h in sent)
    fake_backend(monkeypatch, ["answered", "refused", "answered"])
    assert warmup.main([]) == 1
    assert "NOT WARM: 1 path(s) refused" in capsys.readouterr().out
