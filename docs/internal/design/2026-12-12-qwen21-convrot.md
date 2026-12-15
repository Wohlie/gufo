# Qwen-Image 2.1 Base: local ConvRot evaluation

Use the existing image edit API and a separate Comfy import path, not the LLM service, Turbo or a GGUF conversion. Base source: `aae29a6897c3007a80af6c13c7eafae9407de4f9`. The model sources match `v0.41.0`. Keep the stock BF16 and Turbo paths.

## Hardware gate

On 2026-12-12, Linux 7.0.0-44-generic, host ROCm 7.2.0, HIP 7.2.26015, clang 22, AMD-SMI 26.2.1: Ryzen AI Max+ 395, gfx1151. [AMD specifications](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html) allow wave32 and wave64. HSA reports 40 CUs, 80 SIMDs, 32 waves/CU, 2 MiB L2 and 32 MiB L3. HIP reports 20 WGPs, wave32, 2,048 resident threads/WGP and per-block limits of 1,024 threads, 65,536 bytes LDS and 196,608 32-bit registers. Do not size a block for 128 KiB LDS.

RAM available before calibration: 117 GiB, load 1.00/1.05/1.00, GPU idle, 2 GiB carveout and 112 GiB GTT (not additive free RAM). Sensor snapshots before/after: 648/2426 MHz, 30/37 °C, 11.36/87.03 W PPT. No reported power cap. rocprofv3 lists occupancy, L2, LDS conflict and wave counters, not PC sampling. Counter availability is not a collected profile.

Run `tools/bench/build.sh gfx1151_peak` and `/tmp/gfx1151_peak` in an empty scratch environment. For the small control change only `bytes` from `2ULL << 30` to `8ULL << 20` in a scratch copy. HIP events time three warm launches, without allocation or upload. All checksums passed.

| Working set per buffer | Read GB/s | Write GB/s | Copy GB/s (both directions) |
| --- | ---: | ---: | ---: |
| 8 MiB | 656.06 | 642.00 | 839.99 |
| 2 GiB | 241.14 | 221.69 | 210.94 |

WMMA issue rates: 57.21 INT8 TOPS vs 55.45 BF16 TFLOPS. `v_wmma_i32_16x16x16_iu8` in the calibration binary; 37 VGPRs, zero spills. Two dependent INT8 WMMA with eight FP32 convert/multiply/FMA triples: 42.23 TOPS. The read-only crossover estimate is 237 operations/byte. These are ceilings, not edit speedups. Capture real shapes and traffic, including first and cached steps, before selecting wave size, tiling or packing. Compare integer WMMA, packed dots and supported library paths with preparation and scaling included.

## Model boundaries

Use only local safetensors and verified local metadata. Check all names, dimensions, scales, groups and byte ranges. Require the lockfile tokenizer hash. Verify processor, Base flow scheduler and VAE statistics against installed sources. Missing resources fail by name. No model downloads. Vision, VAE and unquantized layers keep their precision. Gather and inverse-rotate only requested embedding rows; the encoder consumes pre-final-norm features, not vocabulary logits.

For Kitchen's eager path, rotate groups of 256 with the normalized regular Hadamard, then quantize per activation row, accumulate signed products in INT32 and apply FP32 row and channel scales before output rounding. Verify actual dispatch separately. Keep gate rows before up rows. Compare exact integer sums, finite outputs, relative L2 and cosine on shared inputs. Start from the upstream 0.01 block relative L2 limit; do not infer quality from seeds.

Keep immutable INT8 bases. Evaluate Lightning's 128 rank-16 deltas on original activations, not rotated coordinates. Exercise omission, explicit empty set, 0, 0.5, 1, repeated sets, reversal and invalid targets. No silent fallbacks.

## Local UI and acceptance

Use an isolated ComfyUI instance and private transport, no restart of existing services. Use `qwen-image-2.1-int8` and `lightning` as server aliases. In separate 01e and 02c copies, default to ComfyUI. Select lazily before model preparation. Keep prompt display and PNG output common. Send ordered image parts, no latents, no personal data in logs. Reject invalid responses, timeouts and more than ten images. Keep optional prompt refinement independent of the sampling seed and off for comparison.

Verify native → Gufo → native with load evidence. Use synthetic one-, two- and three-image edits, 640×928, four steps, guidance 1, Lightning 1, seed 21021. Compare Euler/simple to Gufo's actual schedule, inspect results, and report cold and three or more warm uncached timings separately, including seed-only and prompt changes. Separate loading, preparation, encoder, adapter, denoising, VAE, peak memory and HTTP total. Report incomplete or slower paths explicitly.

## Reproduce locally

Research/evaluation only. See [model license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE). From the separate Gufo checkout on the host, set `C` to the Comfy storage root containing `models/loras` and `custom_nodes/WohlieQwen`, `M` to the Comfy-Org Qwen-Image-2.1 directory, and `TOKENIZER` to a local `tokenizer.json` matching the Base lockfile. The approved first build fetches compiler/build dependencies, **not model artifacts**. No system install. The preparation step uses `docker cp` on the existing Comfy container, even stopped; `--container` selects a different name. It refuses to overwrite an existing root. It links the three original weight files and the tokenizer; do not move those sources.

```sh
export C M TOKENIZER
# Optional: use the same absolute path in every terminal to isolate a new build.
export QWEN21_BUILD_DIR="$PWD/build/qi21-review"
T=tools/models/qwen_image_21
"$T/build_local.sh"
# Once, only if build/comfy-base does not yet exist:
python3 "$T/prepare_comfy.py" "$M" "$TOKENIZER" build/comfy-base
"$T/local_edit.sh" test
"$T/local_edit.sh" serve
```

In a second terminal with `C` and `M` exported, run:

```sh
COMFYUI_ENABLE_MIOPEN=1 MIOPEN_FIND_MODE=FAST tools/models/qwen_image_21/local_edit.sh comfy
```

Open `http://127.0.0.1:18195`, use one of the `Backendwahl` copies under `Kinderbuch/` and supply images in its own input area. Comfy's installed workflows are mounted read-only. The isolated UI uses `build/q21-eval/{input,output,user}` unless `RESULTS` is set. Both processes bind **only** loopback, using host networking in this disposable container. This does not connect a bridge-networked container on port 8188 to host loopback. Do not expose port 18189 publicly. The image server maps `qwen-image-2.1-int8` with `lightning` as the default. Explicit `[]` selects no adapters. Stop only these test processes with Ctrl-C when finished.

### Fresh replay setup

Stop the disposable UI and server first. Use an idle GPU, no simultaneous requests and only synthetic data. Use the same `comfyui:latest` image (local SHA-256 `a5bc45a100c3aa1fe0affb111573bc1af470449947e1f985cb2dd737dce6ddb4`; PyTorch 2.12.0a0, ROCm 7.13 prerelease, Kitchen 0.2.42). The one-shot probes run without networking. Torch is on HIP even where the scripts say `cuda`.

Use two Bash terminals at the checkout root, both with `C` and `M` set and exported as above. The host Python needs `requests` and Pillow; leave assertions enabled. Start in **B** (client). Create a new evidence root for every attempt, including retries. Both producers use one flat directory: `edit_replay.py` reads the native inputs there and writes `gufo-*.png` alongside them. The two relative links expose those files under the names the verifiers expect. No historical evidence is needed.

```bash
set -C
T=tools/models/qwen_image_21
E=$(mktemp -d "$PWD/build/q21-replay.XXXXXX") || exit 1
export RESULTS="$E/flat"
mkdir "$RESULTS"
ln -s flat "$E/native"
ln -s flat "$E/api"
printf 'E=%q\n' "$E"
```

In **A** (server), paste the `E=...` line printed by B, then define:

```bash
T=tools/models/qwen_image_21
serve() (
  set -C
  GUFO_QWEN21_EDIT_CACHE="$1" "$T/local_edit.sh" serve >"${E:?}/$2.log" 2>&1
)
```

In **B**, generate all six synthetic input PNGs and the native renders, with the native model cache off:

```bash
export COMFYUI_ENABLE_MIOPEN=1 MIOPEN_FIND_MODE=FAST
unset REUSE_INPUTS TRACE_SHAPES
for n in 1 2 3; do
  CASES="$n:off" RUNS=6 STEPS=4 "$T/local_edit.sh" reference >"$E/native$n.jsonl" || break
done
```

For each pair below and in later replay sections, run the **A** command in the comment first. `serve 0` disables the Gufo edit cache; `serve 1` enables it. Wait for the new server to listen on `127.0.0.1:18189` (see `$E/<name>.log`), run **only the next client command** in B, then stop that server in A with Ctrl-C before the next pair. Never append to or reuse a log. Stop on any error. Generate all 18 Gufo baseline PNGs **without reuse**, starting cold for each reference count:

```bash
# A: serve 0 base1
python3 "$T/edit_replay.py" "$RESULTS" --refs 1 --runs 6 >"$E/base1.jsonl"
# A: serve 0 base2
python3 "$T/edit_replay.py" "$RESULTS" --refs 2 --runs 6 >"$E/base2.jsonl"
# A: serve 0 base3
python3 "$T/edit_replay.py" "$RESULTS" --refs 3 --runs 6 >"$E/base3.jsonl"
```

Keep both shells for the [reuse controls](#reproducing-the-search-and-exactness-checks) and [figure switches](#reproduce-figure-switches). Optional switch/limit tests (128×128) and separate non-timed diagnostics in B:

```bash
# A: serve 0 edges
python3 "$T/edit_replay.py" "$RESULTS" --edges >"$E/edges.jsonl"
# With the server stopped:
"$T/local_edit.sh" operators
"$T/local_edit.sh" trajectory  # requires rocprofv3
```

Runs 0–3 repeat 21021 without caching the result; 4 changes only the seed (native reuses conditioning); 5 changes the English direction instruction (native reuses prepared images). Gufo rebuilds conditioning on each request. This is not a cache hit on the finished image. Comfy reference times are synchronized Python stage times, not Comfy HTTP latencies. Gufo HTTP times include transport and PNG serialization. Use the two browser-exported synthetic API graphs with `WohlieQwen/tests/run_gufo_edit.py`, `--port 18195 --input "$RESULTS/input" --backend ComfyUI --run` and then `Gufo`, `ComfyUI`; start the disposable UI with `comfy --cache-none` for uncached graph replays.

## Kernel selection

Kitchen HIP uses the symmetric regular Hadamard matrix `(J - 2 reverse(I))` of order four, tensor power four divided by 16, on contiguous groups of 256. The activation rounds back to BF16, then uses a per-row maximum with floor `1e-10`, nearest-even integer codes and scale `max/127`. Multiply the signed INT32 sum by the FP32 activation and **output-row** scales before rounding to BF16. Floating reduction and reciprocal order can move ties. The eager and encoder paths are not interchangeable with HIP `int8_linear`: the installed Qwen3-VL encode path uses dequantized FP32 linear operations. The independent layer check also compares those. Unquantized vision, normalization and VAE weights stay BF16 in Gufo. The unused language head is validated but not uploaded. No W8A16 fallback.

Wave32 HIP-event medians in ms, five warm launches per candidate. Includes dynamic rotation, quantization and output scaling, not one-time weight packing, LoRA or HTTP. Reusing the same matrix favors caches. Shapes are M,N,K. The reference column is Kitchen HIP, not the native FP32 text encoder.

| Shape | Kitchen | 128×128 | 64×256 | 32×128 | dot4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,4096,4096 | .098 | .167 | .113 | .070 | .032 |
| 33,4096,4096 | .131 | .163 | .111 | .067 | .606 |
| 256,4096,4096 | .303 | .250 | .265 | .232 | — |
| 2320,4096,4096 | 2.486 | 2.284 | 2.261 | 2.262 | — |
| 4096,4096,4096 | 4.296 | 3.888 | 3.908 | 3.986 | — |
| 2320,12288,4096 | 6.918 | 6.575 | 6.582 | 6.590 | — |
| 2320,4096,12288 | 7.410 | 6.774 | 7.035 | 6.737 | — |
| 2320,1024,4096 | .812 | .638 | .628 | .608 | — |

Dot4 for M=1; 32×128 for M≤256 or N=1024, otherwise 128×128. The latter uses 182 VGPRs, 8 theoretical waves/SIMD, no spills, versus 90 and 16 for 32×128. Wave64 128×128 at M=2320 took 2.300, 6.745 and 7.056 ms for square, up and down respectively. No additional dispatch for tiny near-ties. WMMA tiles use registers for accumulation; the dot split uses 1 KiB LDS. For M=2320 square, 77.85 GOP / 2.284 ms ≈34 TOPS. At least 16.8 MB weights, 19 MB BF16 input, 19 MB quantized writes/reads and 19 MB output, plus row scales; 0.31 ms at measured streaming bandwidth vs 1.36 ms at peak arithmetic. Rotation alone 0.093 ms. Compute is the likely limit there; M=1 has only two operations per weight byte and is cache/launch sensitive. This is a roofline inference, not a measured stall breakdown. `rocprofv3 --kernel-trace --stats` works; `--pmc SQ_WAVES` aborted inside `hsa_ven_amd_aqlprofile_get_info`. No measured LDS conflicts or wave residency counters.

The `gfx1151` compiled object contains 20 `v_wmma_i32_16x16x16_iu8` and four `v_dot4_i32_iu8` static sites. To inspect, copy the `convrot.hip.o` under `build/qi21` into a scratch directory, run `/opt/rocm/llvm/bin/llvm-objdump --offloading convrot.hip.o` there, then `llvm-objdump -d --mcpu=gfx1151 *gfx1151`. `trajectory` records live dispatches and compares the Gufo and Comfy samples with identical starting noise and sigmas. A shared seed alone is not numerical parity.

Native shape trace (two diagnostic steps): 625/1797 text rows with one/three references, 72 calls each to 4096×4096, 1024×4096 and 12288×4096, 36 to 4096×12288. Vision input 2320×1152 per reference. DiT: 128 attention, 32 fused gate/up and 32 down projections per chunk. Row-contiguous inner dimension, fused gate/up stride 24576. At one reference without cache, 4671 rows each step. With KV caching, separate 2351/7003 condition rows once and 2320 target rows per step. Gufo splits the contiguous gate/up and corresponding scales into two views sharing one rotation. A separate FP32 Lightning branch uses the unrotated input. Across all 128 real targets, relative L2 against the BF16-rounded double-precision delta oracle was 0.00000718 at 0.5 and 0.00002299 at 1. The immutable bases survive removal and reselection.

## Qualification and limits

The largest sampled projection relative L2 against Kitchen HIP was 0.000856 (cosine ≥0.9999995); gathered embeddings 0.00000311. Against the actual FP32 encoder arithmetic it was 0.009568 (cosine ≥0.999954), close to the 0.01 per-layer gate. Finite checks passed. The one-reference, four-step `rocprofv3` probe recorded 1076 large and 72 narrow WMMA launches (6.009 s and 0.017 s), 656 rotations (0.188 s), 476 one-time weight packs (0.301 s), one embedding gather and 512 Lightning up/add kernels (0.613 s excluding SGEMM and conversion). These counts fit 252 language and 4×224 DiT projections. No integer dot kernel expected for this prefill-heavy edit. Adapter factors added 64 MiB. The probe PNG matched the HTTP PNG exactly.

For 2320 target tokens, Comfy Euler/simple used sigmas 1, 0.845880, 0.646578, 0.378815, 0. Gufo FlowMatch Euler uses 1, 0.756855, 0.442431, 0.02, 0 (terminal stretch). In the timing runs Gufo scales references to 864×1248 vs Comfy 640×928. Image RNGs differ. In the separate diagnostic, Comfy used Gufo's exact starting noise, sigmas and reference dimensions, not necessarily its pixel resampling, tokenization, arithmetic or adapter rounding. Relative L2 was 0 for noise, 0.06064 for step-0 velocity and 0.02934/0.05863/0.07976/0.07973 for successive latents; decoded RGBA 0.06035 (cosine 0.99742). **No end-to-end numerical parity.** The 0.01 projection threshold must not be interpreted as a bound on compound trajectory drift.

With the installed default disabling MIOpen, some native runs exceeded 90 s inside Qwen3-VL's `Qwen35VisionPatchEmbed` Conv3d call. The successful three-reference control took 63.79 s warm. Enabling MIOpen alone exceeded 90 s during VAE decode. With both variables above, an isolated FP32 visual patch convolution took 4.4–4.9 ms warm, relative L2 8.08e-7 vs the corresponding linear map. The two switches are experimental controls, not changes to the installed service. Masked attention fell back to SDPA in the native reference runs. None of this identifies the cause of the earlier user-service incident.

Both workflow copies were imported in ComfyUI 0.47.0. With cache disabled, browser-exported graphs and synthetic RGBA teapots produced these **ComfyUI web API** times in seconds, including save: 02c 28.510 → 21.870 → 25.028, 01e 54.054 → 33.783 → 52.161 (native → Gufo → native); 01e with two references via Gufo 23.875. The first native render ran before Gufo started. Each native run expanded ten internal node events and loaded VAE, encoder and DiT; neither occurred for Gufo. Three Gufo selections produced three HTTP edits. Native repeats were byte-identical. The Gufo process retained about 19 GiB during subsequent native renders: lazy execution does not unload it. The HTTP boundary accepted ten synthetic references, rejected eleven, malformed images and an unknown adapter with 400. Omitted adapters matched the configured default, scale zero matched `[]`, and 0.5, 1, repeat and reset behaved as expected. No prompt enhancer was used or registered.

## Matched edit measurements

Seconds, synthetic drawings, 640×928, seed 21021, Base + Lightning 1.0, four steps, guidance 1.0. Native controls use the two MIOpen environment variables above. No output-cache hits. Process-cold, not disk-cold: Gufo cold HTTP includes first upload and packing, excludes 0.30–0.35 s server model mapping. Native cold includes 3.11–3.35 s loading and 16–17 ms adapter setup. The first Gufo adapter switch took 64–74 ms, subsequent identical selections 0 ms. Warm = three fresh renders, median [min, max]. Changed seed = 21022; changed prompt = right instead of left.

| Refs | Path | Cold | Warm | Seed only | Prompt only |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Comfy stages | 28.769 | 18.948 [18.947,18.949] | 11.774 | 18.708 |
| 1 | Gufo HTTP | 21.965 | 14.657 [14.599,14.726] | 14.667 | 14.644 |
| 2 | Comfy stages | 42.402 | 31.992 [31.976,32.008] | 18.215 | 31.584 |
| 2 | Gufo HTTP | 30.532 | 23.677 [23.657,23.722] | 23.692 | 23.673 |
| 3 | Comfy stages | 58.065 | 46.959 [46.853,46.970] | 25.984 | 46.209 |
| 3 | Gufo HTTP | 40.433 | 33.573 [33.573,33.604] | 33.571 | 33.538 |

| Refs | Path | Reference preparation | Multimodal encoder | Denoise incl. prefill | VAE decode | Peak GiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Comfy | .223 | 6.905 | 11.017 | .805 | 19.08 |
| 1 | Gufo | .311 | 1.981 | 11.784 | .508 | 21.58 |
| 2 | Comfy | .424 | 13.309 | 17.456 | .806 | 19.08 |
| 2 | Gufo | .620 | 4.027 | 18.447 | .506 | 22.09 |
| 3 | Comfy | .637 | 20.289 | 25.218 | .809 | 19.30 |
| 3 | Gufo | .930 | 6.101 | 25.959 | .506 | 24.15 |

Warm stage medians. Gufo preparation includes reference VAE and conditioning projections; vision resizing is in encoder. Gufo peak is process DRM GTT + VRAM sampled every 100 ms; Comfy peak is allocated PyTorch memory, excluding allocator reserves and non-Torch allocations. Not comparable as exact footprints. Gufo's measured advantage is mostly encoding, **not** denoising. With native conditioning reuse, a seed-only change is faster in Comfy. The comparison also changes reference size, arithmetic, schedule and RNG; it does not isolate a causal INT8 speedup.

At seed 21021, both paths retained one character, yellow cap, blue shirt and red projecting nose. Both faced right instead of the requested left with one and two inputs; both faced left with three. Neither reliably drew a curved nose. Gufo introduced a shirt seam in the two-input case and an interrupted brim line with three. No duplicated character or copied style-scene background in these cases. No identity-preservation claim for real photographs. Keep ComfyUI as the default. Local measurements, PNGs, loader events and dispatch statistics are under `build/q21-evidence/`; they are not published or installed.

## Faster repeated edits: local runner

The previous tables describe the initial INT8 build. The first local `serve` optimization used one in-memory edit entry. It has been superseded by the [figure cache](#figure-cache). Set `GUFO_QWEN21_EDIT_CACHE=0` before starting the local server to disable reuse. The generic executable defaults to off. This is for a trusted, single-user loopback server: prompts and intermediate tensors may stay resident until replacement or process exit. There is no on-disk cache or returned-image reuse.

The key uses ordered resized RGBA SHA-256 digests and dimensions. Background, steps or canvas changes recompute conditioning but can reuse the same visual features and projected reference latents. Changing installed adapters drops both levels. Seed never enters the key. Each edit resizes and hashes the references again, constructs noise, runs all requested target denoising steps and decodes the VAE. The cache skips CFG, strength below 1, observers, non-ConvRot paths and large canvases. Retention requires at least 12 GiB free device budget and 15 GiB available host RAM, and at most 16,384 condition rows. The gate is checked during requests, not by a background eviction service. The measurements immediately below precede the image-prefix optimization: at that point single-reference edits repeated the joint first step and prompt changes recomputed the entire prefill.

Measured loopback seconds against **the prior Gufo build**, same synthetic inputs and settings as above. Warm median [min, max] of three renders, one each for cold, new seed and changed prompt. Each reference count started with a fresh process. Peak is sampled process DRM usage, not the limit or idle allocation.

| Refs | Cold | Before warm | New warm | Seed only | Prompt only | Peak GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 21.037 | 14.657 | 11.626 [11.603,11.627] | 11.631 | 12.224 | 21.68 |
| 2 | 29.848 | 23.677 | 10.322 [10.304,10.327] | 10.342 | 19.592 | 23.50 |
| 3 | 39.377 | 33.573 | 12.350 [12.340,12.352] | 12.362 | 27.576 | 25.77 |

All 18 timed PNGs matched the pre-optimization Gufo PNGs byte for byte. This preserves the earlier limitations vs native ComfyUI. The additional Linux host-memory gate was applied after timing; the timed machine had ample host headroom. New-seed and changed-prompt samples are not medians. Warm measurements benefit from intermediate reuse and are not estimates of kernel-only speedup.

### Reproducing the search and exactness checks

After the [fresh replay setup](#fresh-replay-setup), the optional kernel search runs in B with the server stopped:

```bash
hipcc -O2 -ffp-contract=off --offload-arch=gfx1151 -std=c++20 -I. \
  "$T/tune_convrot.hip" -o "$E/tune_convrot"
"$E/tune_convrot" >"$E/timing.csv"
```

IDs 1–30 vary WMMA wave tiles and wave arrangements on 17 shapes. IDs 31–50 vary rank-16 output rows and thread count on three shapes. ID 0 is the prior per-shape dispatch. Each of three sweeps produced 590 measurements including controls, with randomized interleaving, five rounds for matrix products and nine for LoRA. The last sweep additionally poisoned WMMA destinations with NaNs to catch missing stores. The three selected variants beat their controls on all tested shapes in their dispatch ranges in all three sweeps. Median reductions across these per-shape measurements: #9 5.93%, #27 4.05%, #32 58.21% (only the Lightning up/add kernel). Small M retains the original WMMA dispatch. The 1,536-row crossover is a conservative dispatch heuristic, not a measured optimum for every possible image size.

**Reuse controls.** Run the first two pairs even if going straight to the figure replay. Use a fresh cache-off server for each control family. As above, run each commented command in A, its client in B, then stop A's server. Let the verifier create each `--out` directory. Keep the whole directory, including the phase evidence; regenerate controls with missing evidence rather than reusing old hashes.

```bash
# A: serve 0 small
python3 "$T/verify_reuse.py" "$E" --events "$E/small.log" --control-only --out "$E/small"
# A: serve 0 prompts
python3 "$T/verify_reuse.py" "$E" --events "$E/prompts.log" --vary-control --out "$E/prompts"
# A: serve 1 reuse
python3 "$T/verify_reuse.py" "$E" --events "$E/reuse.log" --invalidate "$E/small" --out "$E/reuse"
```

The replay checks actual cache hits and denoising events, PNG equality and cache-off hashes after content, order, size and adapter-scale changes. For per-case cold measurements use `--refs 1`, `--refs 2` or `--refs 3` separately with a new cache-on server, log name and output directory each time. Historical local evidence: `build/q21-evidence/speed/` (`sweep*.csv`, `variants.json`, `performance.json`, phase logs, hashes and memory samples).

## Targeted image-prefix optimization

With the same reference images, changing the instruction no longer requires recomputing every reference row. A single stable K/V prefix and a replaceable tail share one entry. The GPU compares projected input bits and rotary tables through the **end of the last image**, not just the reused rows: attention within an image can cross chunk boundaries. Attention limits must also match. A miss computes the full condition. The joint first pass can keep head-major K/V for later seeds; the new path excludes joint passes below 128 target rows and adapters other than rank 16. The original CFG and diagnostic paths do not share requests. The segmented attention kernel loads eight adjacent BF16 values per lane, preserving FP32 value accumulation order. Q/K/V share the FP32 Lightning input conversion.

Local HTTP measurements against the preceding optimized Gufo build. Same synthetic drawings, 640×928, seed 21021, Base + Lightning 1.0, four steps, guidance 1. No image output cache. Warm median [min, max] of three renders in seconds. Other columns are single requests, including a change to seed 21022 and a left-to-right prompt change. All times exclude process launch.

| Refs | Cold | Warm | New seed | Prompt before | Prompt now | Peak GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 20.354 | 8.076 [8.065,8.081] | 8.089 | 12.224 | 8.876 | 22.51 |
| 2 | 29.584 | 9.983 [9.974,9.986] | 9.995 | 19.592 | 11.599 | 23.83 |
| 3 | 39.054 | 11.905 [11.901,11.909] | 11.927 | 27.576 | 14.440 | 26.14 |

On the three-reference prompt change, prefill fell from 13.292 s to 0.669 s. The separate attention probe measured 6.2–8.4% less kernel time (16 heads, 2,320 query rows, two and three segments, seven timings per variant per sweep). This is not an end-to-end speedup claim. The two- and three-reference seed-only cases improved by about 3–4%, less than the earlier targets.

All 39 final server PNGs matched independent controls: ten per reference count (including longer/shorter prompts, restoration and a subsequent seed change), plus nine changes/resets of content, order, size and adapter scale. Replay also checked actual prefix hits and denoising phases. This does not establish parity with native ComfyUI, all sizes, real photos or other ROCm versions. Requalify the BLAS reduction order after driver or library changes. The rank probe checks 81 row-count/offset combinations bitwise, not an exhaustive proof.

Use the [fresh replay setup](#fresh-replay-setup) and both [reuse controls](#reproducing-the-search-and-exactness-checks) from the same run. In B:

```bash
# Optional rank probe with the server stopped:
hipcc -O2 --offload-arch=gfx1151 -std=c++20 "$T/check_rank16.hip" -lhipblas -o "$E/check_rank16"
"$E/check_rank16"
# A: serve 1 chained
python3 "$T/verify_reuse.py" "$E" --events "$E/chained.log" \
  --vary "$E/prompts" --invalidate "$E/small" --out "$E/chained"
```

Evidence under `build/q21-evidence/prefix/`: `performance.json`, `final1`–`final3` replays, `previous` cache-off controls from the prior executable, `*.log` phases, sampled DRM memory (`*.mem`), attention trials (`*.csv`). The selected vector load is variant 8 in `vector-*.csv` and variant 1 in `layout-*.csv` against variant 0. The comparison executable `gufo.previous` is local only.

## Five projection trials

Three randomized sweeps of 34 shapes, seven HIP event samples per variant, four weight buffers per sample. All five alternatives matched the previous projection bits. On the 2,320-row DiT projection mix (four attention, gate, up and down), the median estimated savings from the isolated timings were 0.88% for transposed WMMA, −10.09% reversing grid traversal, −1.86% grouping eight row tiles, −0.78% pairing stores and 2.26% transposing with two K fragments per iteration. Only the last variant was retained, limited to large MLP projections. The production-object disassembly shows 24 and 32 signed INT8 WMMA instructions in the two specialized loop bodies. Direct production dispatch versus the old kernel passed all 34 bit comparisons.

Same replay and settings as above. Warm HTTP medians [min, max] in seconds, three renders per count. The other scenarios are single requests.

| Refs | Warm before | Warm now | New seed | New prompt |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8.076 | 7.999 [7.972,8.007] | 8.021 | 8.799 |
| 2 | 9.983 | 9.923 [9.886,9.924] | 9.921 | 11.509 |
| 3 | 11.905 | 11.845 [11.809,11.868] | 11.838 | 14.326 |

All 39 PNGs matched the preceding build, including the nine change/reset checks. The measured gain is small (0.5–1.0% warm); these are separate server runs, not a guarantee under different load. Local evidence: `build/q21-evidence/five/` (`r1.csv`–`r3.csv` for production flags, `ab.csv`, `isa.txt`, `edit1`–`edit3`, `performance.json`, `tests.log`). The preliminary compiler sweeps `a.csv`–`c.csv` are excluded because the requested loop unroll did not take effect.

## Figure cache

As of 12 December 2026 the local launcher enables three in-memory budgets per model. The same ComfyUI nodes, prompts and ordered `image[]` uploads work without names or manual IDs. Nothing is reserved up front.

| Maximum retained GPU tensor storage | Contents | Reuse rule |
| ---: | --- | --- |
| 4 GiB | Vision features, deep visual features, projected VAE input | Canonical resized RGBA SHA-256 and dimensions, independent of slot |
| 4 GiB | Qwen3-VL K/V and pre-final-norm hidden state | Longest common ordered image prefix, identical tokens, causal suffix with absolute positions |
| 24 GiB | DiT contexts, up to eight alternative prompt tails per primary | Same canvas, steps, background and adapter state; verify projected inputs, rotary tables and visibility limits through the last common image before sharing |

An exact prompt hit still samples new noise from the requested seed, runs all four steps and decodes the VAE. Images with different roles never exchange contextual features. A replacement image invalidates the dependent suffix; a reordered set can still reuse the independently encoded inputs. Alternative prompt tails pin only their own figure. A changed figure gets its own full K/V after partial prefill so that eviction cannot leave a dangling prefix.

The limits charge entire pool blocks, including the parents of slices. They do not cap live inference, model weights, scratch or host metadata. Least recently used entries leave first within a tier. Before and during requests, pressure sheds DiT contexts before encoder state and individual inputs. The normal cache gate requires 12 GiB free device budget and 15 GiB available host RAM; large requests also check their working set. Changing installed adapters, unsupported modes or loss of memory telemetry clears retained state. Only successful requests publish new entries. DiT retention remains limited to 16,384 condition rows; larger sets can still reuse image features. Restarting the process clears all state.

### Local comparison

Synthetic edits on gfx1151, 640×928, four Lightning steps at strength 1, CFG 1, one HTTP observation per change. The earlier build used a single context. Histories differ: the new replay keeps the server running across reference counts and skips the three repeated warm renders. Seed-only times did not materially improve.

| References | New prompt before | New prompt now | Restore earlier prompt now | Seed change now |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8.799 s | 8.431 s | 8.072 s | 8.025 s |
| 2 | 11.509 s | 10.552 s | 9.960 s | 9.960 s |
| 3 | 14.326 s | 12.741 s | 11.873 s | 11.881 s |

In a **separate 256×192 two-step** test, changing only slot three took 9.48 s versus 20.63 s with reuse off. Returning to the first combination with a new seed took 0.80 s versus 20.78 s. After enough distinct triples to evict the full entry, returning to it took 7.19 s using the surviving prefix. Peak sampled process DRM usage was 48.81 GiB, including weights, scratch and retained state. The largest combined retained tensor count reported was 27,953 MiB.

All 46 replay PNGs matched their controls including duplicate references, landscape rotation, reordering, prompt length crossing the 6,144-row prefill boundary, canvas and LoRA changes. Isolated ComfyUI replayed synthetic `01e → 02c → 01e → 02c` with node caching disabled. Both returns hit Gufo's exact context, denoised again and reproduced identical RGBA pixels.

The grouped attention path reads eight K/V heads directly instead of expanding to 32. A paired-seed DiT block experiment preserved every output bit but showed no repeatable throughput gain (one reference: 105.70 vs 106.29 ms, three: 158.52 vs 158.77 ms, sequential vs paired). Keep the existing multipart `n` series: consecutive seeds share cached preparation but denoise independently. Two warm outputs via `n=2` took 16.11 s versus 16.06 s for separate requests.

### Reproduce figure switches

Complete the [fresh replay setup](#fresh-replay-setup) and generate both [reuse controls](#reproducing-the-search-and-exactness-checks) for the final command. The first pair below creates a third, independent cache-off control directory for `--compare`. Use a new server in A per pair, run its client in B, then stop the server. Both modes check actual phases; controls must show no cache hits. The verifiers save timings and hashes, not uploaded images.

```bash
# A: serve 0 figures-off
python3 "$T/verify_figures.py" "$E" --events "$E/figures-off.log" --control-only --out "$E/figures-off"
# A: serve 1 switch
python3 "$T/verify_figures.py" "$E" --events "$E/switch.log" --compare "$E/figures-off" --out "$E/switch"
# A: serve 1 edit-fig
python3 "$T/verify_reuse.py" "$E" --events "$E/edit-fig.log" --quick \
  --vary "$E/prompts" --invalidate "$E/small" --out "$E/edit-fig"
```

Local evidence: `build/q21-evidence/figures.ExQvHc/` (`control2`, `swaps`, `edits`, `comfy-results.json`, `performance.json`, `pair*.txt`, `candidate-tests.log`). The preceding executable is saved locally as `gufo.previous`.
