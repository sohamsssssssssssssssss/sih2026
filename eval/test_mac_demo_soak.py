from eval.mac_demo_soak import latency, phases, window


def sample(t, available, rss=1):
    return {"time": t, "available_bytes": available, "mps_driver_bytes": t, "mps_current_bytes": t, "rss_bytes": rss}


def test_question_windows_split_cold_load_from_warm_questions():
    samples = [sample(0, 90), sample(1, 50), sample(2, 40), sample(3, 70), sample(4, 60), sample(5, 80)]
    questions = [{"question": "a", "started": 1, "ended": 2, "latency_s": 1.0},
                 {"question": "b", "started": 4, "ended": 4.1, "latency_s": 0.1}]
    assert window(samples, 4, 4.1) == {"min_available_bytes": 60, "max_mps_driver_bytes": 4,
                                       "max_mps_current_bytes": 4, "max_rss_bytes": 1}
    assert window(samples, 10, 11) is None
    result = phases(samples, questions, before=100)
    assert result["cold_first_question"]["min_available_bytes"] == 40
    assert result["warm_questions"]["min_available_bytes"] == 60
    assert result["server_cost_bytes"] == 60
    assert latency(questions)["warm"] == {"b": {"n": 1, "mean_s": 0.1, "max_s": 0.1}}
