from eval.mac_demo_memory import summarize


def test_summary_uses_worst_headroom_and_independent_memory_peaks():
    threshold = 3 * 2**30
    samples = [(1.0, threshold + 100, 850, 400, 900), (2.0, threshold, 700, 500, 800)]
    summary = summarize(samples, 600, {"grounding", "counting"})
    assert summary == {
        "samples": 2,
        "minimum_available_bytes": threshold,
        "headroom_target_bytes": threshold,
        "headroom_target_met": True,
        "sampled_peak_mps_driver_bytes": 850,
        "sampled_peak_mps_current_bytes": 500,
        "sampled_peak_rss_bytes": 900,
        "process_peak_rss_bytes": 600,
        "resident_adapters": ["counting", "grounding"],
    }
    assert not summarize([(0.0, threshold - 1, 0, 0, 0)], 600, ())["headroom_target_met"]
