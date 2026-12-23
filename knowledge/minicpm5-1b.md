# MiniCPM5-1B / MiniCPM5-2B — Core AI conversion notes (reusable techniques)

MiniCPM5-1B (OpenBMB, Apache-2.0) is a plain `LlamaForCausalLM` (1.08B, GQA 16:2, RoPE θ=5e6,
RMSNorm, SiLU, explicit `head_dim` 128, untied head, vocab 130560, 128K, hybrid Think/No-Think).
The port produced no model-specific code — it's three reusable levers worth keeping.

## 1. Plain-Llama → the stock exporter via a `llama → mistral` remap

The stock `coreai.llm.export` graph registry has families for qwen2/qwen3/gemma/mistral/… but **no
`llama`**. A plain `LlamaForCausalLM` is architecturally identical to the **Mistral** builder minus
the sliding window: GQA + RoPE + RMSNorm + SiLU, **no qkv bias** (qwen2 has it), **no qk-norm**
(qwen3 has it), and the Mistral builder already honors an explicit `config.head_dim`. So:

```python
# coreai_models/models/registry.py — MODEL_TYPE_REMAPPING
"llama": "mistral",
```

is a one-line unlock for *any* plain-Llama checkpoint. Unregistered HF ids also need
`--experimental --compute-precision float16`. Validate with greedy parity vs HF (token-exact).

## 2. Clean weight-only INT8 without a custom decode-pipelined export

The macOS `--compression int8` preset is **iOS-palettization-only** (`AssertionError: palettization
is only supported for iOS variant`), and the zoo's int8 LLM bundles come from per-model
`export_*_decode_pipelined.py` scripts (none exists for plain Llama). But `coreai.llm.export
--compression-config <yaml>` accepts a **`quantization_config`** (macOS torch-pre-export via
coreai-opt `quantize_pytorch_model`) — write **symmetric per-channel int8, absmax (NO clipping;
clipping craters the big-vocab LM head — absmax keeps it lossless), SDPA/RoPE/RMSNorm excluded**
(see `conversion/minicpm5_int8sym.yaml`). coreai-opt has only PTQ/palettization/pruning — **no
GPTQ/AWQ** — so symmetric-per-channel int8 is the clean ceiling; int4 hits the non-QAT cliff.

## 3. Ship a DYNAMIC-shape bundle for the iPhone (pipelined engine), not a static iOS export

> **Superseded 2026-09-15 for the engine-create claim**: on iOS 27.0 (24A435) with coreai-build 3600.83.1 the
> stock `--platform iOS` static bundle loads and runs on the Neural Engine through the unmodified Apple main
> `StaticShapeEngine`. The dynamic bundle is still the GPU path; the static bundle is the ANE path. See the
> 2026-09-15 section at the end.

`EngineFactory.autoDetectVariant`: **dynamic structure → pipelined engine** / **chunkedStatic →
staticShape engine**. A `coreai.llm.export --platform iOS` static bundle is detected as
chunkedStatic and routed to the staticShape engine, which expects `extend_*` / `load_embeddings`
multi-graph functions an FM-format bundle doesn't provide → `NSPOSIXError 2` at engine-create on
device. The **dynamic** FM-format bundle (the macOS default export) routes to the **pipelined
engine** and runs unchanged on both macOS and iPhone. So for the CoreAIChat / pipelined path, ship
the dynamic bundle (sideload to `Documents/models/<name>`; `LanguageBundle` + `EngineFactory`
load it like any pipelined model). Cold first-load is one-time (~45 s JIT spec); the cache persists
→ warm loads ~2–5 s, so AOT (`.aimodelc`) is unnecessary.

Chat EOS: base `eos_token` is `</s>`, but the chat template ends turns with `<|im_end|>` (130073) —
set the bundle's tokenizer `eos_token` to `<|im_end|>` (as Qwen ships) or generation never halts.
That is necessary, not sufficient: the per-channel bundle carried the right eos and still never
halted, because its head could not produce the token (see the 2026-09-09 section).

## Result

iPhone 17 Pro (`PipelinedBench`): **int8 decode 66.8 / prefill 68.0 tok/s, 24/24 token-exact vs HF
fp32 (lossless), 1.0 GB** — ~2.2× fp16 (decode is bandwidth-bound → half the weight read ≈ double
throughput) at no quality cost. 🤗 `mlboydaisuke/MiniCPM5-1B-CoreAI`. **Superseded 2026-09-09:**
that per-channel bundle's 24/24 was true and irrelevant — its LM head was dead from vocab id ~65024
up and it never emitted `<|im_end|>`; the section below has the measurements and the replacement.

**Mac is the opposite — for PER-CHANNEL int8.** On a compute-rich M4 Max int8 is ~59 tok/s vs fp16's
~208 — when bandwidth isn't the bottleneck the per-channel dequant overhead dominates. **This is a
property of the granularity, not of int8**: the 2B section below measured per-block-32 int8 at
1.6× *fp16's* Mac decode. The per-channel bundle is an iPhone win only; per-block-32 wins on both.

## App integration (CoreAIChat — applies to any Think-mode model)

- **Generation budget.** MiniCPM5 is hybrid Think/No-Think and the `<think>` trace alone can run
  several hundred tokens, so a small `maxNew` cap (the app shipped 1024) truncates the answer
  mid-stream. Cap generously (4096) — the model emits its own eos well before that.
- **Decode-rate measurement.** The chat loop must NOT re-decode the whole token list + push a
  SwiftUI update on every token (O(n²)) *inside* the decode timer — it drags both the measured and
  the experienced rate below the true model rate (in-app read ~59 vs the 66.8 bench). Throttle the
  live refresh to ~25 fps and **exclude the UI-callback time from the decode timer**; after that the
  in-app rate matches `PipelinedBench`. Full write-up: `int8-head-and-decode-measurement.md`.

## 2026-09-09 — the shipped 1B never halted: per-channel int8 kills LM-head rows from id ~65024 up

The per-channel int8 bundle published as rev `5ad650f` (07-20 re-export, coreai-torch 0.4.1) ran
every chat turn to the token cap. Kit `chat-cli` and Apple's `llm-runner` agreed, greedy and
sampled, Think and No-Think; the fp32 reference stops the no-think turn `1+1=?` after `1+1=2` at
step 5 with `<|im_end|>` at p=0.873 (top-2 margin 0.80). The bundle's tokenizer already declared
`<|im_end|>` as eos and its prompt ids were identical to the reference's (18 ids), so neither the
template nor the eos declaration was the variable. What was:

- **Teacher-forcing through the engine locates it in the LM head, by vocab id.** `llm-runner
  --inference-engine-variant coreai-sequential --continuation <text> --print-logits` scores a
  continuation token by token (the pipelined engine refuses logits; `--raw-tokens` cannot be
  combined with `--continuation`, so the context is text with the runner adding BOS — check the
  printed context-token count equals the reference's). At `1+1=2` → `<|im_end|>` the bundle gave
  the stop token P=0.0000 (not in its top-5; top-1 `.` at logit 17.5 where fp32 has `.` at 17.5
  and `<|im_end|>` at 20.0). Same for `\n\n` (130063) after `</think>` (fp32 0.9999 → 0.0000),
  ` OpenAI` (130051, 0.93 → 0), `粒子` (65039, 0.98 → 0), ` chromosomal` (65528, 0.38 → 0),
  ` IRA` (65047, 0.94 → 0); while `.lineTo` (65023, 0.98 → 0.99), ` Buckingham` (65020, 0.29 →
  0.27), `神話` (64512, 0.96 → 0.95) and every token below are healthy to ~0.01. Sixteen probes:
  everything ≤ 65023 alive, everything ≥ 65039 dead; 65024 = 127 × 512 sits in the window. Prompts
  came from the fp32 reference (P(target) ≥ 0.2 required) — a probe the reference itself does not
  predict measures nothing, which is also why `<|im_start|>` after a user turn (fp32 P=0.0) is not
  evidence of anything.
- **Why 24/24 token-exact never saw it.** The capital-of-France spec's expected ids top out at
  10296, the alphabet's at 1435, the four free-run prompts are low-id English. A token-exact gate
  proves the rows it exercised; a 130k-row head with its top half dead passes any prompt whose
  continuation lives in the bottom half. `<|im_end|>` (130073) is the one high-id token every chat
  turn must produce, so **a chat-templated turn that reaches EOS is the probe** — and the old
  `cli/coreai_verify.py` read a bundle running past the oracle's stop as "continued past, nothing
  disagrees". It now treats the stop as a step (`--chat no-think --prompt "1+1=?" -n 16
  --must-stop-within 16`): old 1B FAIL (5/6, then runs to the cap against a 0.80-margin stop),
  rebuilt 1B PASS (6/6 and stops). The device spec `minicpm5_1b_b32` in PipelinedBench carries the
  same turn as its oracle prompt with `130073` as the last expected id.
- **One variable at a time, and what each arm said.** A fresh per-channel export today (same
  coreai-torch 0.4.1 / coreai-opt 0.2.1 / coreai-core 1.0.0b2) reproduces the shipped bundle's
  logits to four decimals at every probed position — so "old toolchain" is refuted; the per-channel
  recipe is the artifact. Per-block-32 (`minicpm5_int8sym_b32.yaml`, the 2B's), the CLI's default
  `4bit` preset (int4 per-block-32 with clipping, 608 MB) and fp16 (`--compression none`) are clean
  on every probe (im_end at step 5: 0.867 / 0.846 / 0.875 vs fp32 0.873). Not separated: whether
  the per-channel weights are already wrong in the IR (quantizer or converter) or the runtime's
  per-channel int8 matmul mishandles rows past 65024 — the graph's dynamic logits keep it off the
  CPU python runtime, and `coreai-build inspect` prints op counts, not constants. Both engines
  (pipelined greedy, sequential teacher-forced) show it identically.
- **Two wrapper traps found on the way.** `coreai.llm.export` with no compression flag is not
  fp16: its macOS default is the `4bit` preset (the export dir is even named `*_4bit_dynamic`);
  fp16 needs `--compression none` — `export_minicpm5.py --qconfig none` does that now. And the
  exporter runs with cwd = the coreai-models checkout, so a yaml path relative to the caller
  ("conversion/x.yaml") is "file not found" there; the wrapper resolves it to absolute.

**Ship:** the 1B moved to per-block-32 (recipe, card, HF revision, kit pin). Measured on the rebuilt
bundle — iPhone 17 Pro `PipelinedBench`: decode 61.7 / prefill 65.6 tok/s,
nat 24/24 (alphabet) + oracle 6/6 incl. the stop, engine ready 7.3 s; M4 Max
`llm-benchmark` 512p/1024g: 246.6 decode / 6649 prefill tok/s (the per-channel
1B measured ~59 on the same protocol class; block scales land on the fast quantized-matmul path, as
the 2B section below predicted). Think-mode `1+1=?` halts after 171 tokens.

## MiniCPM5-2B (2026-09-06 release) — the recipe, one YAML apart

`openbmb/MiniCPM5-2B` is the same `LlamaForCausalLM` family scaled up — 42 layers × hidden 2048,
intermediate 6144, GQA 16:2, `head_dim` 128, RoPE θ 5e6, no scaling, untied 130560-vocab head,
128K, the same `</s>` vs `<|im_end|>` (130073) chat-EOS split — so the port is the three levers
above with **zero new model code**: the `llama → mistral` remap already in the overlay, one
`AIModelMetadataFields` entry for the new id, and `export_minicpm5.py --hf-id openbmb/MiniCPM5-2B
--qconfig minicpm5_int8sym_b32.yaml` (the wrapper grew both flags; the 1B and its per-channel
yaml are the defaults). Shipped bundle: int8 per-block-32, **2.67 GB** (`main.mlirb`
2,674,882,267 bytes — a single 2.49 GiB file); the per-channel sibling is 2.52 GB.

What the re-run taught:

- **Choose the device-gate prompt by margin, not by habit.** The 1B's `PipelinedBench` spec
  free-runs `"The capital of France is"` (no BOS) and scored 24/24 there. On the 2B that same
  prompt has **six knife-edge positions** (fp32 top-2 margin 0.022–0.089; the continuation
  wanders into Python code), so a device mismatch on it would tell you nothing — exactly the
  coin-flip `cli/coreai_verify.py` refuses (`DEFAULT_PROMPT`, margin floor 0.1). Swept eight
  candidates in fp32 first (`prompt_sweep`: raw/BOS × five prompts + a chat-templated one):
  `"The alphabet begins A, B, C, D, E, F,"` clears every one of 24 positions at **min margin
  0.916** (0.996 through the chat template with `enable_thinking=False`); "count to twenty" and
  "days of the week" both carry ties. The 2B spec uses the alphabet prompt; nat == oracle.
- **Mac gate:** `cli/coreai_verify.py` stock backend, fp32 oracle, **16/16 token-exact**
  (`models/minicpm5-2b/gate-minicpm5-2b.json`). The four-prompt free-run
  (`verify_minicpm5.py --hf-id openbmb/MiniCPM5-2B`, 30 tokens) is 2/4 per-channel and 3/4
  per-block-32; see the granularity table below for what the misses are.
- **iPhone 17 Pro (`PipelinedBench`, Release):** **engine ready 28.9 s cold** (a 2.67 GB single-file dynamic bundle JIT-specializes on the phone — no AOT; needs `com.apple.developer.kernel.increased-memory-limit`, and ~3 GB of free storage for the compile cache: the first attempt died with `LLVM ERROR: IO failure on output stream: No space left on device` on a full phone), **nat 24/24 + oracle 24/24**, **decode 22.4 / prefill 27.3 tok/s** (two trials 24.5→20.3; the per-channel bundle measured 22.7 / 28.9 on the same phone the same night — the phone is bandwidth-bound either way, so the block scales cost nothing there). The old "capital of France" spec prompt would have been unusable here (six ties).
- **Granularity decides the Mac number, and it is not subtle.** `llm-benchmark` (512p/1024g,
  5 trials, M4 Max, dynamic bundle so the 512-token prefill runs as one graph):

  | bundle | size | decode | prefill | 4-prompt free-run vs fp32 (30 tok) |
  |---|---:|---:|---:|---|
  | int8 **per-channel** absmax (the 1B's yaml) | 2.52 GB | **25.6 tok/s** | 2018 | 2/4 — one 0.006 tie, one **0.245-margin flip** (`,`→` and` at +10) |
  | fp16 (no compression; control) | 5.03 GB | 80.0 | 2775 | 4/4 |
  | int8 **per-block-32** (`minicpm5_int8sym_b32.yaml`) | 2.67 GB | **127.6 tok/s** | 2654 | 3/4 — only the 0.006 tie remains |

  Per-channel int8 lowers to a slow dequant path on the Mac GPU (the 1B's "int8 is slower than
  fp16" observation); per-block-32 lands on the fast quantized-matmul path the zoo's `int8hu
  block32` bundles use, and comes out **5× the per-channel decode and 1.6× fp16's**, at +155 MB
  (6%). It also removes the one non-tie greedy divergence: with block scales every position
  whose fp32 margin clears 0.1 matches the fp32 oracle, which is the standard the margin-aware
  gate holds a bundle to. The YAML delta is three lines (`granularity: {type: per_block,
  block_size: 32}`, axis resolved per module by the quantizer). **Lead, not measured here:** the
  published 1B bundle is per-channel; the same three-line change should lift its Mac decode by
  the same mechanism.
- **Free-run divergences are read by fp32 margin, not counted.** `verify_minicpm5.py` scores
  exact 30-token text on four prompts. The fp16 control export scores 4/4, so any int8 miss is
  quantization, not the engine; then the margin at the first divergent token says whether it
  matters: `Emma`/`Lily` (0.2126 vs 0.2065, margin 0.006) is a tie any precision may flip;
  `,`/` and` (0.612 vs 0.367, margin 0.245) is a real per-channel error, gone at per-block-32.
- **Publish record.** The per-block bundle was exported with the bare CLI for the A/B, and that
  skipped the wrapper's chat-EOS rewrite: the first Hub commit shipped `</s>` as eos. Tier-1 verify
  against `verify.toml` flagged it (`eos: '</s>', declared expectation '<|im_end|>'`) and the two
  tokenizer files were re-published (weights unchanged; kit re-pinned). The engine still stopped
  cleanly on the wrong file in a chat-template run, so this is the kind of drift only the
  declared-expectation check sees.
- **Spec-decode test bed.** OpenBMB ships `openbmb/MiniCPM5-2B-DSpark`: a 5-layer, 324M
  DSpark draft (7 draft tokens per pass, `num_target_layers` 42, the target's tokenizer) trained
  for exact pairing with this checkpoint. Not ported here; a dense target with an official
  drafter is the cleanest place to measure the verify-cost staircase from
  `spec-decode-ngram-dense.md`, and Apple's `coreai-models` just grew a drafter path
  (DFlash for Muse Glimmer, upstream #228, 2026-09-05).

## 2026-09-15 — the ANE path: Apple's stock static iOS export, gated on the phone

**What ships.** `conversion/export_minicpm5.py --hf-id openbmb/MiniCPM5-2B --ios-ane` = the stock
`coreai.llm.export --platform iOS --compression 4bit_weight_palettized_group32 --max-context-length 4096`
(the `llama → mistral` remap of §1 is all the overlay contributes; the iOS Mistral builder and the
k-means palettizer are Apple's), then `xcrun coreai-build compile … --platform iOS --preferred-compute
neural-engine --architecture h18p`. Static graph set: `prompt_opt`/`extend` × contexts {256, 512, 1024,
2048, 4096} × query {8, 16, 64} + `load_embeddings`/`gather_embeddings`. **Pass `--max-context-length`
for an unregistered hf id** — otherwise the static set is built from `config.max_position_embeddings`
(131072 here). Count `*ANE_region*` entries in the `.aimodelc` (31/31 for both sizes); 0 is the silent
GPU fallback. The metadata `author/license/description` fields need a registry entry
(`export/metadata.py`) or a hand patch — the export only warns.

**How it is judged** (`apps/AneGate`, AneGateRunner — a device app on the
unmodified Apple main package). The static engine exposes `forcedContinuation` + `includeLogits`, so
the gate is two passes over an fp32 `transformers` oracle fixture: a **teacher-forced single-step sweep**
(engine argmax vs oracle token at every step; a mismatch where the oracle's top-2 softmax gap ≥ 0.1 is a
FAIL, below it a knife-edge and excluded) and a **free-running greedy rollout** judged at the first
divergence by the oracle's margin there, the stop included. Three prompts: the alphabet list (24 steps),
a no-think chat turn that ends on EOS, and a 305-id counting prompt that walks `prompt_opt_256_64` into
the 512-context graphs. The tool goes RED on a fixture with one poisoned token before its green is
trusted. Transcripts: `models/minicpm5-2b/gate-minicpm5-2b-ane-device.json`,
`models/minicpm5-1b/gate-minicpm5-1b-ane-device-4bit-FAIL.json`.

**Results (iPhone 17 Pro, iOS 27.0 24A435).** Both sizes ship as `ios-ane-h18p/` (+ `ios-static/`, the IR before AOT): the 2B at Apple's 4-bit default, the 1B at 8 bits.

| bundle | gate | notes |
|---|---|---|
| **2B** 4-bit palettized g32, 1.4 GB | **PASS 3/3** — natural 24/24, chat 8/8 incl. the stop (EOS margin 0.975), long 16/16 | footprint 2.0 GB, warm load 0.24 s; bench app (Apple llm-benchmark method, p512 g1024 n5): decode **48.0 / 38.2 tok/s** over two back-to-back runs (per-trial 50.4 → 36.5, thermal), prefill 1858 / 1494 tok/s; p128 g256 n5: decode 42.8, prefill 1403 |
| **1B** 4-bit palettized g32, 0.65 GB | **FAIL** — natural 24/24 and long 16/16 exact, but the chat turn flips 2 margin-clear steps (k=2 ' How'→' 😊' at 0.593, k=7 ' today'→'?' at 0.995); rollout "Hello! 😊 What would you like me to say?" — fluent, stops, but not the fp32 answer | the fp16-embedding arm reproduces the **same two flips** → the int8 embedding table is not the cause; the 4-bit body/head is (the non-QAT int4 cliff §2 predicted, now measured on the ANE path) |
| **1B** 8-bit palettized g32 (`conversion/minicpm5_pal8_g32.yaml`), 1.3 GB | **PASS 3/3** — natural 24/24, chat 10/10 incl. the stop (EOS margin 0.909), long 16/16 | footprint 1.5 GB, cold load 38 s / warm 0.05 s; bench app p512 g1024 n5: decode **69.6 / 58.6 tok/s** over two back-to-back runs (per-trial 71.3 → 57.4), prefill 2710 / 2364; p128 g256: decode 62.3, prefill 2602; footprint 1.34 GB. **This is the ship for the 1B.** Three arms in one variable each: int8→fp16 embeddings = same flips, 4→8-bit palettization = clean, so the loss was 4-bit precision on the body/head |
| **same-day A/B, p128 g256 n5**, one app with both bundles, ANE-GPU-ANE-GPU | — | **1B**: ANE 8-bit 76.8 / 76.8 decode (3899 / 3865 prefill) vs GPU int8 pipelined 67.1 / 64.4 (2359 / 2270) → +17 % decode, +70 % prefill at equal byte width. **2B**: ANE 4-bit 55.4 / 51.5 (1954 / 1793) vs GPU int8 22.8 / 20.6 (894 / 715) → 2.4× decode, half the weight bytes per token so not equal precision. GPU cold specialization 18.4 s (2B) / 3.6 s (1B) vs ANE AOT load 0.2 s. Records: `models/minicpm5-{1b,2b}/bench-iphone-ane-vs-gpu-2026-09-15.json` |

Chat prompts are model-specific (pick with `explore_chat.py`): "What is the capital of France?" stops
at 0.975 on the 2B but runs past 16 tokens with a 0.002 knife-edge on the 1B; "Say hello." is the 1B's
clean stop (min 0.58, EOS 0.909) and the 2B's self-introduction. "1+1=?" (the dynamic gate's prompt)
stops at 0.80 on the 1B and does not stop on the 2B.

**Two traps met on the way.** (1) The phone's shared app container had 28 GB of stale specialization
cache (`Library/Caches/coreai-cache/…/resources.bin`, one entry per bundle ever loaded); the 2B's first
inference died with `LLVM ERROR: IO failure on output stream: No space left on device`. Overwriting the
two largest day-old `resources.bin` with zero-byte stubs via `devicectl device copy to` freed 9.6 GB (no
delete command exists); the affected bundles re-specialize on their next load. (2) A failed
`devicectl device install app` (`CoreDeviceError 3002 Connection interrupted`) leaves the previous app
under the same bundle id, so the next launch runs *that* app — check for `installationURL` in the
install output before launching.
