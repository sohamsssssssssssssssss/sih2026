# Offline Mac adapter parity

The [preregistered gate](../../docs/gates/MAC-ADAPTER-PARITY.md) is pinned at `ce9e673`. The offline run used the sealed original adapters, the pinned Qwen base, the frozen eval inputs and the paired Kaggle replies. Both adapters were resident on one FP16 SDPA base on Apple MPS. The [machine-readable report](REPORT.json) records aggregates and artifact hashes.

| Adapter | Paired agreement | Mac exact or Acc@0.5 | Kaggle on the same rows | Decision |
| --- | ---: | ---: | ---: | --- |
| Grounding, 200 rows | 193/200 (96.5%) at paired IoU ≥0.5 | 49.0% | 48.0% | **PASS** |
| Counting, 200 rows | 170/200 (85.0%) | 74.5% | 70.5% | **FAIL** |

Counting required at least 95% verbatim reply agreement and an absolute exact-accuracy gap of at most 3 percentage points. The measured gap was **4.0 points**. Grounding reproduced the result recorded in the local grounding-only report at `e27ada3`.

## Shared-base timing and memory

The parity runs averaged 1.47 s per counting question and 2.10 s per grounding question. After parity, ten cycles each ran counting, grounding and ordinary Qwen VQA in that order in the same process. The probe observed one base load, the same base model and parameter storage after every request, and both adapters still resident. Ordinary VQA used the shared profile with its default generation limit of 50 new tokens.

| Path | Questions | Mean | Median | Slowest |
| --- | ---: | ---: | ---: | ---: |
| Counting | 10 | 1.45 s | 1.44 s | 1.51 s |
| Grounding | 10 | 2.09 s | 2.09 s | 2.54 s |
| Ordinary VQA | 10 | 3.55 s | 3.55 s | 3.97 s |

Across loading, parity and the switch probe, sampled peak MPS driver allocation was **8.60 GiB**, and process peak RSS was **3.48 GiB**. Both draw on unified memory and their peaks are reported separately.

On the 16 GiB Mac, minimum system available memory was **0.83 GiB** overall and **0.83 GiB** during the switching probe. Available memory was sampled every 250 ms as free, inactive and speculative pages, using the [existing headroom method](../../docs/gates/VQA-MAC-PARITY-ATTEMPT2.md). Swap in use went from 249.56M to 4710.31M as reported by macOS. The overall minimum was below the earlier demo's 3 GiB headroom target. This standalone measurement left the demo servers stopped and added no browser workload.

Counting remains unavailable live on the Mac. The Capabilities page continues to report Kaggle-validated results only. Grounding retains its Mac approval.
