# SatQuery Mac demo runbook

**Always run Python as `.venv/bin/python` from the checkout.** Never use the system `python3`: it is a different interpreter (3.14) without the pinned packages, and tests and tools quietly behave differently under it.

## Finale morning

1. Restart the Mac. Don't open Codex, Antigravity, Claude Desktop, Spotify, Docker/OrbStack, Ollama or other agent sessions. Keep only Terminal and one browser.
2. In Terminal, with no servers running, run `cd ~/sih2026-integ && make archive-trace` once. It moves the trace (over 17,000 records by 11 Dec, all held in memory and re-verified on every request) to `data/runtime/trace/archive/`, writes its final record hash, record count and file SHA-256 next to it, and starts a new chain whose first record stores that hash and path. It refuses while the backend is running. `make verify-trace` checks the new chain and every archive it links back to; `/api/traces/verify` reports the linked archive.
   Then check that ports 3000 and 8000 are free and start the demo in the shared profile. The frontend was built once at the freeze with `make build-frontend`; the launcher serves that build and does not rebuild (a build just before the model loads costs memory). If it prints `WARNING: the frontend build is older than these sources`, stop and run `make build-frontend` first:

   ```bash
   cd ~/sih2026-integ
   export SATQUERY_QWEN_MODEL_DIR="$HOME/Models/qwen2.5-vl-3b-pinned"
   export SATQUERY_GROUNDING_ADAPTER_DIR="$HOME/Downloads/grounding-train/adapter"
   export SATQUERY_COUNTING_ADAPTER_DIR="$HOME/Downloads/counting-train/adapter"
   export SATQUERY_COUNT_ABSTAIN=1 SATQUERY_FUSION=1 SATQUERY_CHANGE=0   # finale flag set, see below
   SATQUERY_MAC_ADAPTERS=1 SATQUERY_VQA_MLX=0 SATQUERY_OFFLINE=1 bash scripts/run-demo.sh
   ```

3. In a second Terminal window, run `cd ~/sih2026-integ && make warmup`. It asks one counting, one grounding and one VQA question on `07272.jpg`, so the 7.5 GB base and both adapters are loaded, and it must end with `WARM`. Its traces carry `source: warmup`, so they are not mistaken for judge questions. Run it a second time: each question should now take under ~4 s. Measured on 10 Dec 2026 (finale flags, other apps open, so not a clean memory reading):
   - cold run: counting 32.20 s, grounding 4.34 s, VQA 1.66 s
   - second run: counting 2.26 s, grounding 2.74 s, VQA 1.67 s
   - first judge question after warm-up (06117.jpg, "How many tennis courts are in this image?", abstained): 3.32 s
4. Then run `make demo-check`. Every item must print PASS and the last line must read `ALL PASS`. Its questions are not marked as warm-up in the trace.
5. Open one browser tab at [Ask](http://127.0.0.1:3000/ask) and nothing else.
6. When uploading, choose **Optical aerial or satellite image** only for DIOR-style optical tiles. For any other image, choose **Unknown or other image**. Domain labels follow that declaration (see End-to-end demo check below).
7. Demo abstention check. Upload `06117.jpg`, a DIOR val image kept outside the repo at `~/satquery-demo-inputs/` (see its `README.txt`), and choose **Optical aerial or satellite image**. Ask "How many tennis courts are in this image?". Expect "Low confidence, count not given." Never commit this image.
8. Live VQA at the finale is base Qwen, labelled unverified; 73.25% is the B13 gate result, not loaded live to fit 16 GB. (`SATQUERY_VQA_MLX=0`). Each VQA answer shows the "outside tested domain, unverified" badge.
9. The result heading says how far to trust an answer. **Answer**: a validated tool and every gate check passed. **Checks not run: cloud cover, image statistics**: a validated tool (counting or grounding) in its validated domain, where the only gate warnings are checks that could not run, because uploads carry no cloud metadata and these adapters have no band statistics. **Low confidence**: anything weaker, meaning an unvalidated tool (base-Qwen VQA, land cover, flood, fusion), an "outside tested domain, unverified" label, or a warning that fired (heavy cloud, out of distribution, region unknown). **Low confidence, count not given**: the counting abstention. On the demo, 07272 "How many ships" shows Checks not run. The yellow ship (unverified phrase) and every VQA answer show Low confidence. 06117 shows Low confidence, count not given.

## Finale flag set

Every gated model is behind a flag that is off unless exported. The finale morning uses:

```bash
export SATQUERY_COUNT_ABSTAIN=1 SATQUERY_FUSION=1 SATQUERY_CHANGE=0
```

| Flag | What it does | Gate |
| --- | --- | --- |
| `SATQUERY_COUNT_ABSTAIN=1` | Counting answers "Low confidence: count not given." (status `abstained_low_confidence`) when the frozen abstention rule says the count is unreliable. No probability is shown. | CONFIDENCE-COUNT-V1 failed. Its fallback rule allows abstention to ship with the probability field empty. [Analysis](../results/confidence-count-v1/ANALYSIS.md) · [Erratum](../results/confidence-count-v1/ERRATUM.md) |
| `SATQUERY_FUSION=1` | On a cloudy optical scene (cloud above 50%) that also has Sentinel-1, land cover is answered from S1+S2 late fusion instead of the S1-only reroute. Labelled outside tested domain, unverified; scores uncalibrated. Needs `local-models/fusion-v1/` (hash-pinned). | FUSION-V1: PASS on BigEarthNet Europe under simulated cloud ([ANALYSIS](../results/fusion-v1/ANALYSIS.md)) |
| `SATQUERY_CHANGE=0` | Two-scene change questions keep refusing. The Ask UI cannot pick a second scene, so change is API-only, and the model misreads brightness offsets as change ([guard](change-v2-guard.md)). Set to 1 only for API tests, with two scenes from one product and processing baseline. Needs `local-models/change-v2/` (hash-pinned). | CHANGE-V2: PASS on OSCD non-India cities, reproduced ([README](../results/change-v2-repro/README.md)) |

The soak and `make demo-check` must pass with this set and with all flags off (`unset` the three variables).

### Optional: compare with a plain AI (`SATQUERY_COMPARE`, default off)

`export SATQUERY_COMPARE=1` before `scripts/run-demo.sh` adds a **Compare with a plain AI** checkbox on Ask. With it ticked, after SatQuery answers, the same question and image go to the resident base Qwen2.5-VL-3B with its adapters disabled (`model.disable_adapter()`, no second model load). There are no gates, no abstention, no router and no prompt suffix: the question is sent verbatim, greedy, at the base-Qwen VQA limit of 50 new tokens (`models/qwen_vl/model.py` `MAX_NEW_TOKENS`). It runs after SatQuery's answer, never in parallel, through the shared model lock.

The result shows two columns, **SatQuery** (answer, badges, trust panel) and **Plain model — no checks, no gates**, which carries the fixed note "Same base model without SatQuery's adapters, gates or abstention. For comparison only." The plain reply is shown verbatim, including when it agrees or is right. It is display-only: it never becomes SatQuery's answer and never feeds the gate, router or abstention. It is recorded as a separate `compare_plain` trace event (model id, adapters disabled, token limit, latency, reply). With the flag off, `/ask` and `/health` are unchanged and `?compare=1` is ignored.

The soak exercises it when run with `SATQUERY_COMPARE=1`: it ticks the checkbox and fails unless every question also gets a plain answer.

**Memory result (11 Dec 2026, no restart, not clean: Claude desktop, Electron, Spotify, Safari, WhatsApp, Wispr Flow and two Claude Code sessions open):** with `SATQUERY_COMPARE=1`, 30/30 answered and 30/30 plain comparisons ran; minimum free memory 873,086,976 B (0.81 GiB) vs floor 1.44 GiB: **FAIL**. The same soak with compare off, minutes later on the same open apps, also failed: 1,187,069,952 B (1.11 GiB). Free memory before the servers started was 6.31 GiB for the compare-on run (straight after `next build`) and 8.88 GiB for the off run, and swap grew by about 1.7 GB between them, so this is not a controlled comparison. Sampled peak MPS driver memory was 8.60 GiB in both runs. Compare adds about 2 to 4 s per question (warm means 3.7 to 5.6 s against 1.8 to 3.1 s). **Keep `SATQUERY_COMPARE` off at the finale** unless a clean-restart soak with it on stays above the floor.

## DEMO SETUP

Quit Antigravity, Claude Desktop, OpenCode, VS Code, Cursor, Windsurf, other agent sessions, Docker/OrbStack, Ollama, and extra applications. Keep Terminal or iTerm, Finder, and one browser. The controlling terminal session may have claude-mem helpers. Record those helpers during a memory check.

```bash
osascript -e 'tell application "System Events" to get name of every process whose background only is false'
ps -axo rss,comm | sort -nr | head -20
lsof -nP -iTCP:3000 -iTCP:8000 -sTCP:LISTEN
```

Ports 3000 and 8000 must be free before launch. Use the backend environment from [README](../README.md) with PyArrow 22.0.0. The pinned MLX installation lives under `~/models` and runs offline. Keep the following paths under that directory.

- `.venv-satquery-mac-vqa/bin/python`, with [Mac VQA dependencies](../requirements-mac-vqa.txt)
- `qwen2.5-vl-3b-mlx-8bit/`, including its verified `MANIFEST`
- `satquery-b13-adapter/adapter_model.safetensors`

## Start and warm up

1. From the checkout, run `bash scripts/run-demo.sh`. It serves the existing production build (`frontend/.next/BUILD_ID`) and builds only if there is none or with `--rebuild`; it warns if the build is older than the frontend sources. Build once with `make build-frontend`. It then starts the backend and runs `next start`. It checks both ports before and after the build and prints the Ask URL after both servers respond. Set `SATQUERY_VQA_MLX=0` to turn off the pinned backend worker, which is enabled by default and warms up before the backend serves. Use `bash scripts/run-demo.sh --dev` for hot reload. Next.js puts development output in `frontend/.next/dev` and can regenerate the route type imports when switching modes.
2. Open [Ask](http://127.0.0.1:3000/ask) in the single browser. Confirm that Single-image VQA is available. If the worker is unavailable, check the backend startup log and the paths above.
3. Upload the bundled `tests/fixtures/punjab-s2.tif` and ask “Are there roads in the image?” Confirm that the result displays its experimental label.
4. Clear the selected scene, enter Ludhiana, choose Sentinel-2, and select 2026-10-01 through 2026-11-17. Ask “What is the land cover?” Confirm the Live scene badge or read the cached-fallback message.
5. Stop the demo with Ctrl-C in the terminal that launched it. The launcher and backend stop their child processes.

See the [fresh-test gate](gates/VQA-MAC-FRESH-TEST.md) and [measurements](../results/vqa-mac-fresh-test/REPORT.md) for the release evidence.

## Frontend process memory

On the demo Mac, the Next.js server's median RSS was **386.9 MiB in dev** and **117.2 MiB in production**. Each mode was started separately with the Mac VQA worker off. After the launcher reported readiness, the measurement made five `/ask` HTTP requests one second apart and read `ps -o rss=` for the listener on port 3000 after each request. This measured the frontend process alone. [RSS samples and verification](plan/INTEGRATION_LOG.md#22-nov-2026--stage-1-smoke-and-production-demo)

With the demo stopped and Google Chrome installed, run `SATQUERY_VQA_MLX=1 npm --prefix frontend run test:e2e` to exercise the production launcher. Run `SATQUERY_OFFLINE=1 npm --prefix frontend run test:e2e -- --grep "offline fallback"` for the separate offline case.

## Serve Counting V2

Run the backend on a Linux NVIDIA CUDA host with the [GPU dependencies](../deploy/requirements-gpu.txt). Use the pinned Qwen base files from the private Kaggle input `sohamssssss/satquery-qwen-pinned` and the complete sealed final `adapter/` directory from Kaggle run `notebook714b8d99bb`. Keep both outside Git and mount them read-only if using a container.

Set `SATQUERY_QWEN_MODEL_DIR` to the base directory and `SATQUERY_COUNTING_ADAPTER_DIR` to the adapter directory containing `ARTIFACT.json`. For the GPU Compose setup, place the final adapter directory at `counting-v2-adapter/` under the mounted models root. Start the backend and check Counting on Capabilities. On an optical image, ask “How many ships are in this image?” A malformed reply produces “No answer”. Live counting is available with the matching offline Apple MPS profile. Mac config, validated on DIOR test (V2-Mac), passed all four checks at 75.2% exact on the reused 1,000-row sample. The Mac-to-Kaggle parity decision remains FAIL. [V2-Mac report](../results/counting/v2-mac/REPORT.md) · [Mac parity and shared memory](../results/mac-adapter-parity/REPORT.md).

## Offline Mac grounding and counting parity

Use the [preregistered decision rules](gates/MAC-ADAPTER-PARITY.md). The harness opens the same sealed adapters and shared FP16 MPS provider as the app, with no bitsandbytes and with CPU fallback disabled. It emits an aggregate report only. The app checks grounding against the PASS in `results/mac-adapter-parity/REPORT.json` and counting against the sealed independent PASS in `results/counting/v2-mac/scores.json`. Live use requires matching artifacts, platform and runtime versions.

Keep these inputs outside Git. Paths are examples and can be changed by environment variables or arguments.

| Input | Expected path or contents |
| --- | --- |
| Pinned Qwen base | `~/Models/qwen2.5-vl-3b-pinned/`, including both safetensors shards, their index, processor and tokenizer files |
| Grounding adapter | `~/Downloads/grounding-train/adapter/` from notebook426e9d4e36 |
| Counting adapter | `~/Downloads/counting-train/adapter/` from notebook714b8d99bb |
| Both adapter directories | The entire sealed final directory, including `ARTIFACT.json`, `adapter_config.json`, `adapter_model.safetensors`, and all other files named in the receipt |
| Grounding eval | `~/Datasets/satquery-grounding-v1/satquery-grounding-baseline-pack.zip` or the extracted pack directory with its original `MANIFEST.json`, `items.jsonl`, and images. Pass the frozen Kaggle `grounding-adapter-eval/adapter-eval.jsonl` as the reference. |
| Counting eval | Frozen private `eval-v2.jsonl` from `sohamssssss/satquery-counting-v2-rows` and `counting-v2-eval/adapter-real.jsonl` from the Kaggle eval. For images, pass the pinned original archive as `DIOR-VOC-pinned.zip` (7,423,852,627 bytes, SHA-256 `7a386a56ba815333627d89d3b8b372d1af2a07b78955c017530ec62b7f1e0540`) or the exact frozen V2 `counting-pack.tar` (SHA-256 `035adab38dd1a1a3ebba097f38351f282ae7c6a0b751b3bcd8d9477b5f3cb53b`). Optionally pass an extracted JPEG directory with `--counting-folder` for byte comparison. |

On the Mac, use a Python environment with PyTorch MPS, Transformers, PEFT, Accelerate, Safetensors and Pillow. The completed parity report records the tested versions. Stop the demo before measuring, then run with both adapters preloaded to measure shared memory:

```bash
export SATQUERY_QWEN_MODEL_DIR="$HOME/Models/qwen2.5-vl-3b-pinned"
export SATQUERY_GROUNDING_ADAPTER_DIR="$HOME/Downloads/grounding-train/adapter"
export SATQUERY_COUNTING_ADAPTER_DIR="$HOME/Downloads/counting-train/adapter"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0

.venv/bin/python -m eval.mac_adapter_parity --task both \
  --grounding-pack "$HOME/Datasets/satquery-grounding-v1/satquery-grounding-baseline-pack.zip" \
  --grounding-reference "$HOME/Downloads/grounding-adapter-eval/adapter-eval.jsonl" \
  --counting-pack "$HOME/Datasets/DIOR-VOC/DIOR-VOC-pinned.zip" \
  --counting-rows "/private/tmp/satquery-counting-v2-rows/eval-v2.jsonl" \
  --counting-reference "$HOME/Downloads/counting-v2-eval/adapter-real.jsonl" \
  --output "/private/tmp/mac-adapter-parity-both.json"
```

Use `--task grounding` or `--task counting` with only that task’s arguments for a single-adapter check. Read both peak figures separately because MPS and process memory use the same unified memory pool. After recording the aggregate report, run `SATQUERY_MAC_ADAPTERS=1 bash scripts/run-demo.sh` with the same artifact paths. This profile uses the shared base for ordinary Qwen VQA and skips the separate B13 MLX worker. The regular launcher retains the B13 path. The shared profile measured 0.83 GiB minimum system headroom with the demo servers stopped. [Three-path timing and memory measurements](../results/mac-adapter-parity/REPORT.md).

In Ask, choose the input type when uploading an image. The rules mark an answer **validated domain** when the image has three native RGB channels, the uploader identifies it as optical aerial or satellite imagery, and the requested DIOR class or normalized Grounding V1 expression is in the frozen evaluation vocabulary. Other accepted inputs are **outside tested domain, unverified**. SAR and inputs with extra spectral bands are refused. The rules rely on input format and uploader declaration. They use no learned imagery classifier.

## Automated memory soak

`eval.mac_demo_soak` runs the 30-question soak below with no clicking. It records available memory before any server starts, starts the instrumented backend and the production frontend, and drives one headless Chrome tab. It records each question's latency, answer, tool and memory, then stops both servers. Stop the demo before running it, and build the frontend first (next section):

```bash
cd ~/sih2026-integ
export SATQUERY_QWEN_MODEL_DIR="$HOME/Models/qwen2.5-vl-3b-pinned"
export SATQUERY_GROUNDING_ADAPTER_DIR="$HOME/Downloads/grounding-train/adapter"
export SATQUERY_COUNTING_ADAPTER_DIR="$HOME/Downloads/counting-train/adapter"
.venv/bin/python -m eval.mac_demo_soak --output-dir "$(mktemp -d /private/tmp/satquery-soak.XXXXXX)/run"
```

It prints the aggregate summary and writes `soak.json` and `samples.jsonl`. It exits non-zero unless all 30 answers come from the expected tools.

**Accepted floor (clean Mac, 9 Dec 2026, after restart):** 30/30 answered, minimum free memory ~1.54 GB (1,542,406,144 B = 1.44 GiB). The 3 GiB target is **not met** on 16 GB. This is a known limit.

2026-12-10 after restart, Terminal only, finale flags on: 30/30, min free 1.49 GiB (1,599,848,448 B) vs floor 1.44 GiB: PASS; 3 GiB target not met; abstention and fusion not exercised by this soak (same counting image every time; no cloudy S1+S2 question).

**Finale flag set (10 Dec 2026, c24881d, no restart; not clean: claude-mem/agent sessions ~1.6 GB):** 30/30 answered, warm p50/p95 1.66/2.71 s, 0 counting abstentions, minimum free memory 1,473,593,344 B (1.37 GiB), 69 MB below the accepted floor. The Claude Code session and claude-mem helpers (~1.6 GB) were resident. They left 0.84 GiB less available before launch. The servers' own peaks matched 9 Dec (MPS driver 8.60 vs 8.59 GiB, backend RSS 4.75 vs 4.94 GiB). Fusion loads on first use and no soak question uses it, so its ~90 MB of weights are not included. Not a clean floor: repeat after a restart without those helpers.

The table below was measured 3–4 Dec 2026 with other desktop apps still open (not a clean run). [Full report](../results/mac-demo-memory/REPORT.md).

| | Before (80a2b0a) | Now |
| --- | ---: | ---: |
| Minimum available | 1.32 GiB | 1.61 GiB |
| MPS driver, peak during a request | 8.60 GiB | 8.59 GiB |
| MPS driver, idle between requests | 8.55 GiB | 7.46 GiB |
| Backend RSS, cold load / warm | 3.96 / 0.55 GiB | 4.79 / 0.58 GiB |
| Warm latency: counting / grounding / VQA | 1.52 / 2.59 / 1.47 s | 1.57 / 2.61 / 1.50 s |

The fp16 weights hold 7.05 GiB, and a request needs up to ~1.5 GiB more. Getting further below that requires output-changing options that need new gates (listed in the report). None is applied.

## End-to-end demo check

With the demo servers running, `make demo-check` (`.venv/bin/python -m eval.demo_check`) asks fixed questions on the repo's demo scenes and prints PASS/FAIL for:

- counting, grounding (box inside the image) and yes/no VQA on `data/demo/grounding/07272.jpg`; a base-Qwen VQA answer must carry "outside tested domain, unverified"
- the refusal of 07272.jpg uploaded as SAR and of the 4-band `tests/fixtures/punjab-s2.tif`
- the "outside tested domain, unverified" label on a non-DIOR LoveDA image uploaded as "Unknown or other image"

- a domain label on the same LoveDA image declared optical aerial. The label follows the uploader's declaration ("validated domain"). With `SATQUERY_COUNT_ABSTAIN=1` this count abstains: the check then requires "Low confidence: count not given." and reads the label from the answer's evidence, where the UI also shows it.

Each check also asserts the answer status (`checks_not_run` for counting or grounding in the validated domain, `low_confidence` for an unverified domain and for VQA). Its requests send `X-SatQuery-Source: demo-check`, so their trace records carry `source: demo-check` and are not taken for judge questions.

## Measure memory after a fresh restart

The automated soak above replaces the two-window manual procedure in this section. Use the manual procedure only if headless Chrome is unavailable.


Build the frontend before restarting so the build does not affect the measurement:

```bash
cd ~/sih2026-integ
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 npm --prefix frontend run build -- --webpack
```

After restarting, leave Codex and other applications closed. Use Terminal to start the production frontend and the instrumented Ask backend. Open just one browser tab once both servers are ready. In the first Terminal window, run:

```bash
cd ~/sih2026-integ
export SATQUERY_QWEN_MODEL_DIR="$HOME/Models/qwen2.5-vl-3b-pinned"
export SATQUERY_GROUNDING_ADAPTER_DIR="$HOME/Downloads/grounding-train/adapter"
export SATQUERY_COUNTING_ADAPTER_DIR="$HOME/Downloads/counting-train/adapter"
export SATQUERY_MAC_ADAPTERS=1 SATQUERY_MAC_GROUNDING=1 SATQUERY_VQA_MLX=0 SATQUERY_OFFLINE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
measurement_dir=$(mktemp -d /private/tmp/satquery-finale.XXXXXX)
printf 'Memory report will be written to %s/memory.json\n' "$measurement_dir"
.venv/bin/python -m eval.mac_demo_memory --output "$measurement_dir/memory.json"
```

In the second Terminal window, run:

```bash
cd ~/sih2026-integ
SATQUERY_INTERNAL_API_URL=http://127.0.0.1:8000 NEXT_TELEMETRY_DISABLED=1 \
  npm --prefix frontend run start -- --hostname 127.0.0.1 --port 3000
```

Open [Ask](http://127.0.0.1:3000/ask). Confirm that Counting and Grounding are available on this host before treating the soak as a three-path measurement. Upload `data/demo/grounding/07272.jpg` as optical aerial imagery. Ask “How many ships are in this image?”, “Locate a yellow ship.” and “Are there boats visible in the image?” in that order. Wait for each response before submitting the next and repeat the cycle ten times in the same tab. Confirm that each path served a result and leave the browser tab open while you stop the backend with Ctrl-C.

Read the printed JSON or run `cat "$measurement_dir/memory.json"` in the first window. It reports minimum available system memory from 250 ms samples, sampled peak MPS driver allocation, backend peak RSS and resident adapters. For a complete three-path soak, confirm both adapters are resident and compare minimum available memory with 3 GiB (3,221,225,472 bytes). A result below 3 GiB with all answers correct is the accepted limit recorded under “Automated memory soak”.
