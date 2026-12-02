# Offline Mac adapter parity

The [preregistered gate](../../docs/gates/MAC-ADAPTER-PARITY.md) is pinned at `ce9e673`. The report uses the frozen original JPEGs, annotations and paired Kaggle outputs. The [machine-readable report](REPORT.json) contains aggregates and artifact hashes.

| Adapter | Paired agreement | Mac exact or Acc@0.5 | Kaggle on the same rows | Decision |
| --- | ---: | ---: | ---: | --- |
| Grounding, 200 rows | 193/200 (96.5%) at paired IoU ≥0.5 | 49.0% | 48.0% | **PASS** |
| Counting | — | — | — | Awaiting the sealed final adapter and pinned eval images |

Grounding ran offline on MPS with FP16 and SDPA. Mean time was 2.27 s per question and median time was 2.41 s. Sampled peak MPS driver allocation was 9,204,023,296 bytes (8.57 GiB), with process peak RSS of 4,779,802,624 bytes (4.45 GiB). These are separate measures of unified memory. The run loaded the base and grounding adapter. Peak memory with both adapters remains unmeasured.

The CUDA evidence is unchanged. With the matching artifacts and runtime, the shared Mac profile may serve grounding. Counting remains unavailable live on the Mac pending its own parity result.

A local Ask API smoke test loaded the sealed grounding adapter on MPS, returned a box with the validated-domain label, and served a subsequent base-Qwen VQA question from the same loaded model object. The separate B13 MLX worker was inactive in this profile.
