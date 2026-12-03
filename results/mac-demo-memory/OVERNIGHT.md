# Overnight run, 3–4 Dec 2026

Branch `integration/spine-v1`, starting from `80a2b0a`. All commits are local and nothing was pushed. Details and tables are in [REPORT.md](REPORT.md).

**Most important thing to do when you wake up:** restart the Mac, keep every other app closed, and run the automated soak once:

```bash
cd ~/sih2026-integ
export SATQUERY_QWEN_MODEL_DIR="$HOME/Models/qwen2.5-vl-3b-pinned"
export SATQUERY_GROUNDING_ADAPTER_DIR="$HOME/Downloads/grounding-train/adapter"
export SATQUERY_COUNTING_ADAPTER_DIR="$HOME/Downloads/counting-train/adapter"
.venv/bin/python -m eval.mac_demo_soak --output-dir "$(mktemp -d /private/tmp/satquery-soak.XXXXXX)/run"
```

The frontend build from tonight survives a restart. Overnight the minimum was 1.61 GiB, with Codex, Antigravity, Claude Desktop, Spotify and opencode all open. That number cannot tell whether the demo clears 3 GiB on a clean machine. If it still falls short, option C in the report (MLX 8-bit base with ported adapters) is the real fix. It needs new gates.

| Goal | Status | Commit | Evidence |
| --- | --- | --- | --- |
| 1. Automated soak | Done | `e676705` | 30/30 answered, all by the expected tools. Answers identical in every round. `/private/tmp/satquery-overnight/soak-baseline/` |
| 2. Output-identical memory cut | Done (one accepted, one rejected) | `5d31ca2` | 400/400 parity replies and 3/3 soak answers byte-identical, plus 30/30 soak answers. `/private/tmp/satquery-overnight/{ref-A,ref-B,C2}.json`, `soak-after-C2/` |
| 3. Output-changing options | Done (written, none applied) | `b34fe3f` | REPORT.md, "Options that change outputs" |
| 4. Counting input size | Done (sensitive, so resize applied) | `9d7a2f8` | 40/200 replies changed at 1024. 800x800 inputs bypass the resize (guard plus a byte-for-byte unit test). `/private/tmp/satquery-overnight/{count-sizes,G4}.json` |
| 5. Demo check | Done | `9e0a91f` | `make demo-check`: ALL PASS on the live servers |
| 6. Runbook | Done | `1a937e3` | `docs/RUNBOOK.md` |

## Memory before and after

| Measure | Baseline (80a2b0a) | After (C2) |
| --- | ---: | ---: |
| Available before servers | 10.81 GiB | 10.07 GiB |
| Minimum available (target 3 GiB) | 1.32 GiB | 1.61 GiB |
| Server cost (before minus minimum) | 9.49 GiB | 8.46 GiB |
| MPS driver, peak in a request | 8.60 GiB | 8.59 GiB |
| MPS driver, idle between requests | 8.55 GiB | 7.46 GiB |
| Backend RSS, cold load / warm | 3.96 / 0.55 GiB | 4.79 / 0.58 GiB |
| Warm latency: counting / grounding / VQA | 1.52 / 2.59 / 1.47 s | 1.57 / 2.61 / 1.50 s |

The cold-load RSS and cold first question (24.9 vs 30.0 s) differences come from run-to-run load variance. C2 doesn't touch loading.

Where the memory goes:
- The base loads once, as 7.57 GB of fp16 weights on MPS.
- The tied embeddings share one copy. LoRA is unmerged, and the two adapters add about 35 MB.
- No CPU copy is kept after load.
- `inference_mode` was already on.

The 8.6 GiB driver peak is weights plus about 1.5 GiB of in-request working memory and allocator cache. The 5.1 GB RSS from the hand-measured run is a load-time transient: the fp16 model is built on the CPU before it moves to MPS, and once warm RSS is about 0.5 GiB.

Accepted, C2: `torch.mps.empty_cache()` after every request. Outputs are identical. It lowers idle memory by about 1.1 GiB. It can't lower the in-request peak.

Rejected, C1: loading straight onto MPS (`device_map="mps"`) to remove the CPU copy. It failed twice with `torch.OutOfMemoryError: MPS command buffer execution failed: Insufficient Memory` in transformers' threaded loader, with 11.9 GiB available, so no output diff could be produced. It was reverted. It also targeted the cold-load dip (2.02 GiB), which isn't the binding minimum (1.32 GiB warm).

Determinism control: a second recording with unchanged code in a fresh process was byte-identical, so exact equality is a meaningful gate on this Mac.

## Counting input size

07272.jpg gave `1` ship at 512, 1024, 1200x800 and 800x1200. On the 200 frozen parity rows (all native 800x800), resizing to 1024 changed 40 replies: 37 present and 3 absent. Present exact went 54 → 57 and absent exact 95 → 92. Counting now resizes to 800x800 like grounding. 800x800 inputs skip the resize, and every V2-Mac row is native 800x800, so V2-Mac still applies. A unit test checks the byte-for-byte pass-through. The post-change identity rerun only exercised the new code through the 07272.jpg soak question, which was unchanged. Its parity rows call the shared runtime directly and don't reach the resize. Five new tests cover it.

## Demo check

All items PASS:
- frontend
- capabilities
- counting `1 (ship)`, validated domain
- grounding box [0.274, 0.168, 0.695, 0.832], inside the image, labelled outside tested domain because "a yellow ship" isn't in the frozen vocabulary
- VQA `Yes, 1`
- SAR-declared and 4-band refusals
- a non-DIOR LoveDA upload as "Unknown" labelled unverified

"Optical aerial" on 07272.jpg gives validated domain for counting. **The same LoveDA image declared optical aerial also gets "validated domain"**, because the label rules trust the declaration. The runbook now says to upload non-DIOR images as "Unknown or other image".

## Tests

Final run: `.venv/bin/python -m pytest -q` gives 1491 passed and 48 skipped, up from 1480 passed / 48 skipped at the start. Frontend `npm test` gives 51 passed. No goal left a failure behind.

## Decisions and caveats

- The frozen counting rows `eval-v2.jsonl` were missing from `/private/tmp`, wiped by a reboot. I re-downloaded them from your private Kaggle dataset `sohamssssss/satquery-counting-v2-rows` with the existing Kaggle CLI. The SHA-256 matches the pin `88f5ca23…`. Nothing was installed.
- **`/private/tmp` is cleared on restart.** The finale-morning restart will delete `eval-v2.jsonl`, the reference recordings and the soak JSON under `/private/tmp/satquery-overnight/`. Copy them somewhere durable outside the repo if you want to keep them. The aggregates are in REPORT.md.
- I did not close your apps. All measurements were taken with them open, so the absolute available-memory figures are pessimistic and move between runs. Backend-owned figures (MPS, RSS) are the reliable comparison.
- The soak and the demo check need a current frontend build (`NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 npm --prefix frontend run build -- --webpack`). I rebuilt it once at the start.
- The untracked `config/` directory (Codex state, including `secret_key`) was not touched or committed.
- Gates, thresholds, scores files, sealed adapters, prompts, decoding and models are unchanged. Only aggregates and hashes are in the repo. Per-row replies stay in `/private/tmp`.
