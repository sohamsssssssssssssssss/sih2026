from eval.mac_demo_memory import summarize


def test_summary_uses_worst_headroom_and_independent_memory_peaks():
    threshold = 3 * 2**30
    samples = [(threshold + 100, 850), (threshold, 700)]
    summary = summarize(samples, 600, {"grounding", "counting"})
    assert summary == {
        "samples": 2,
        "minimum_available_bytes": threshold,
        "headroom_target_bytes": threshold,
        "headroom_target_met": True,
        "sampled_peak_mps_driver_bytes": 850,
        "process_peak_rss_bytes": 600,
        "resident_adapters": ["counting", "grounding"],
    }
    assert not summarize([(threshold - 1, 0)], 600, ())["headroom_target_met"]
