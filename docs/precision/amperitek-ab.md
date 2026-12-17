# AmperiteK development A/B: Qwen4-35B-A3B

**Scope: one laptop, one text-only workload configuration, 2026-12-17.**
All four suites ran faster in this session. **None passed every control.**
The results do not establish a minimum speedup at equal resources. Compatibility,
output identity, memory use and throughput can vary on another system.
See [kernel changes and precision checks](amperitek-decode.md) for the mechanisms.

## Builds and hardware

- Windows 11 x64, Core i9-12950HX, 32 GiB DDR5-4800, RTX 3080 Ti Laptop
  (16 GiB, 58 SMs, `sm_86`), driver 617.42, CUDA 13.5, MSVC 14.44, Python 3.12.10.
- A: local Amperite based on [`b598e89e6`](https://github.com/Artiik373/amperite/commit/b598e89e6dfbae6426d9ec287cfe5bfcbbb8a03b).
  The inherited server retry changes are outside the timed native engine path.
- B: AmperiteK Release, [integrated source](https://github.com/wansucong-stoom/AmperiteK/tree/f5749316dd4528018053a0a0096e149fddb2b5f7).
  The binaries were measured before the source was committed. The hashes below
  identify those binaries; a rebuild can differ.
- A and B used the **same** local multilingual v3.2 merge: NVFP4 experts,
  Q8_0 PLE, FP16 KV, MTP up to 8 tokens. C used B's executable with the matching
  base and a compiled multilingual output head. [Obtain models via Amperite](https://github.com/Artiik373/amperite#models).
  The specific merge and adapter are not included or required for the engine.

| Artifact | SHA-256 |
| --- | --- |
| A executable | `b928b50dede930449b4dc8716e5aeab098692c404594c111ef174883e8047326` |
| B and C executable | `d8417e9b29b97650c4feddf65179089528d679f300aa4602d05e549176712112` |
| Original `basalt-bench` | `27cc07a7f61cd606b16534881b59de3fb17a5c5af8ea4b8a30beb06676585bd5` |
| Expert profile | `ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b` |
| Merged pack, **first 65,536 bytes only** | `53c8a40b5ef08a28a660517892a50ad00f71634c145e1384d6e4b4ccf2c7c40d` |

## Method

The fixed placement is a test condition, **not a recommended serving configuration**.
Every accepted process reported 5,300 GPU expert slots, 11,263 MiB pinned host
experts, zero file spill, one active slot, 11 CPU workers and the same internal
warm-ups (10,241 and 5,377 tokens). Reject the entire process if placement or
warm-up changes. Keep adaptive swaps enabled and compare only identical prompt
orders: earlier requests influence which experts run on the GPU. Even with
greedy sampling a different placement can change floating-point rounding.

The following is the native comparison command in shell notation. Use the
original runner for both builds. Set `BENCH`, `ENGINE`, `PACK`, `FIXTURES`,
`PROFILE` and a fresh `LOGDIR` to absolute paths for each run. The stock
fixtures are in `data/bench`; the profile is `data/profiles/qwen4exp-40x256.prof`.
Build both trees with `cmake --preset amperite -DBASALT_MODELS=qwen4exp`
and `cmake --build --preset amperite`. Alternate processes, never run both
models concurrently. The native test keeps the original first pass and sampling.

```sh
"$BENCH" --engine "$ENGINE" --model "$PACK" --seed 42 --fixtures "$FIXTURES" \
  -t conv,struct,prose -o json --logs "$LOGDIR" -- \
  --gpu 0 --max-context 262144 --max-running 1 --kv fp16 --ple-io direct \
  --drafter mtp --spec 8 --resident-budget-gib 11 --ram-reserve-mib 1024 \
  --expert-profile "$PROFILE" --expert-cache 5300 --adapt-swaps 25 \
  --adapt-every 1 --adapt-decay 0.85 --prefill-cpu-share 0.60 \
  --pool-workers 11 --prompt-cache 0 --grammar on --reproducible --prefill 10240
```

For the other suites start `"$ENGINE" --serve --model "$PACK"` with the same
arguments after `--` above. Add `--vram-reserve-mib 640` only for long generation.
For C use the base pack and append `--lora-head "$HEAD_FILE"`.
Render each [test input](../../tests/data/qwen4exp/amperitek-prompts.json) as
one user message with `Qwen4Template.render_spans(..., enable_thinking=False)`
and `PromptText(...).ids()` using the pack tokenizer. After `READY`, send
`GEN N temperature=0 seed=42 ID,ID,...` on stdin and collect `T` lines until
`DONE`. First send `warmup` with N=128 and exclude it from the comparison.
Send each remaining request independently in this order, then `QUIT`:

| Suite | Requests in order | N per request | Processes |
| --- | --- | ---: | --- |
| Coding | `python`, `typescript`, `cpp`, `technical`, `sql` | 512 | ABBABAAB |
| Short | `korean`, `python`, `json`, `explain`, `sql`, `prose` | 512 | ABBABAAB |
| Native | `conv`, `struct`, `prose` via `basalt-bench` | fixture defaults | ABBA |
| Long | `long_korean`, `long_python` | 8,192 | ABBA |
| Head | `korean`, `python`, `json` | 512 | BCCB |

## Observations

Throughput is **total generated tokens / total engine decode seconds** per
arm. Loading, warm-up, prompt processing and network/UI time are excluded.
A verification window can commit several draft tokens. Windows/s and ms/window
help distinguish faster execution from accepting more tokens. Power in every
table is the mean **enforced limit** sampled via NVML, not consumption.

| Suite | Tokens / windows per arm | tok/s, A → B | Change | ms/window | Windows/s | Limit W, A → B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coding | 10,240 / 3,576 | 138.023 → 172.279 | +24.82% | 20.747 → 16.622 | 48.200 → 60.163 | 157.99 → 154.97 |
| Short | 12,288 / 5,720 | 117.271 → 145.040 | +23.68% | 18.319 → 14.811 | 54.589 → 67.515 | 158.35 → 157.57 |
| Native | 19,166 / 3,882 | 195.434 → 245.418 | +25.58% | 25.262 → 20.117 | 39.584 → 49.708 | 162.71 → 163.01 |
| Long | 32,768 / 12,124 | 133.734 → 168.347 | +25.88% | 20.210 → 16.055 | 49.481 → 62.287 | 164.06 → 163.88 |

The native total is weighted toward structured output (7,230 of 9,583 tokens
per process). Native prose alone rose **19.49%** (163.55 → 164.06 W).
For long Korean fiction and Python the corresponding decode changes were
+24.33% (164.08 → 163.89 W) and +28.58% (164.03 → 163.87 W). For Korean
tokens 6,145–6,656 the **arrival rate** rose 18.24% (164.65 → 164.61 W);
this block metric uses receipt timestamps, not engine decode time.

### Per-process measurements

The following are the recorded `decode_ms` fields for each request in the
order above, excluding warm-up. Pair adjacent runs (1–2, 3–4, etc.) and
orient each pair A → B or B → C. The prompts in a process are not independent
replicates. No pair was removed or time-adjusted for clock differences.

```text
suite   run   limit_W   decode_ms by request
coding  1-A   156.250   3303.3 3375.2 3553.8 4510.2 3675.9
coding  2-B   155.033   2732.7 2846.0 2861.5 3581.1 2895.2
coding  3-B   154.626   2651.5 2730.7 2966.6 3700.0 2921.9
coding  4-A   157.233   3375.2 3494.0 3695.3 4339.1 3529.7
coding  5-B   153.232   2687.6 2729.0 2947.2 3436.6 2862.8
coding  6-A   159.727   3408.6 3561.3 3674.4 4529.1 3629.7
coding  7-A   158.672   3344.5 3429.1 3567.2 4606.7 3588.5
coding  8-B   156.950   2787.1 2731.4 2851.9 3605.1 2912.7
short   1-A   157.358   4911.9 3522.8 3447.1 5305.4 3712.6 4769.3
short   2-B   156.659   4034.9 2886.8 2902.0 4334.8 2866.6 3963.3
short   3-B   156.765   4067.0 2933.3 2810.5 4272.3 2882.4 4136.1
short   4-A   158.245   5224.6 3570.1 3567.6 5453.9 3718.3 4916.6
short   5-B   158.518   4161.6 2906.5 2889.6 4877.9 2844.9 3988.0
short   6-A   159.006   5097.2 3685.6 3584.0 5427.7 3655.1 4786.4
short   7-A   158.772   5164.9 3658.2 3488.9 5443.8 3707.9 4963.1
short   8-B   158.297   4059.5 2815.2 2826.3 4359.7 2910.2 3992.1
native  1-A   162.525   8373.9 30986.6 10108.1
native  2-B   162.928   6846.0 23906.8 8331.3
native  3-B   163.082   6536.7 23866.4 8608.1
native  4-A   162.890   8157.6 30309.5 10133.1
long    1-A   164.047   76845.7 45283.3
long    2-B   163.878   61327.9 35347.3
long    3-B   163.883   62300.1 35670.8
long    4-A   164.076   76864.4 46029.9
head    1-B   153.022   4016.7 2803.3 2780.8
head    2-C   154.706   4138.0 2859.0 2766.6
head    3-C   156.225   4170.3 2926.1 2798.0
head    4-B   153.684   3978.2 2838.4 2919.4
```

### Identity, quality and compatibility

- A and B each generated 74,462 timed tokens over 25,302 windows. All 55,296
  **directly captured** evaluation IDs per arm matched across Coding, Short and
  Long, including hashes for 128 long blocks across both arms. Native timing
  used window, confidence and counter checks; a **separate** protocol replay
  matched 9,583 IDs per arm. These are not 74,462 directly compared IDs.
- B vs C (153.35 → 155.46 W): 3,072 matching IDs and 1,276 windows per arm,
  158.868 → 156.272 tok/s. The memory clock differed by −3.39%; no speed
  ranking follows. This checks a specific merge against its compiled head.
- A Korean diagnostic compared an **intermediate reference build** with
  B, not stock A. All 23,093,760 FP32 verifier logits matched bitwise across
  93 rows (154.03 → 160.03 W). No paired BF16 PPL, KLD or top-1 result is
  available for this pack. Output identity is limited to tested inputs.
- The base, multilingual merge, compiled multilingual head and Uncensored
  merge passed load, list, status, short chat and unload checks. These were
  API smoke tests, not throughput or content-quality evaluations.

### Controls and limitations

The criteria were ±64 MiB for each paired mean (RSS, private working set,
private commit and device-wide VRAM), ±3 W for enforced limit, ±3 °C,
no increase in thermal slowdown counters, and mean clock differences within
2% for SM and 1.5% for memory. The aggregate and each case had to pass.
Clocks and power settings were left under normal system control.

| Suite | Mean B − A in MiB: RSS / private WS / device VRAM / private commit | SM / memory clock change | Limit W, A → B |
| --- | ---: | ---: | ---: |
| Coding | −48.19 / −48.85 / −65.96 / +51.59 | −3.21% / −1.15% | 157.99 → 154.97 |
| Short | −38.89 / −39.76 / −74.64 / +4.17 | −2.76% / −0.19% | 158.35 → 157.57 |
| Native | −38.44 / −39.25 / −74.54 / −308.23 | −2.66% / −3.77% | 162.71 → 163.01 |
| Long | −51.97 / −52.51 / −74.34 / −202.97 | −3.66% / +1.37% | 164.06 → 163.88 |

All 54 paired cases showed lower sampled means and maxima for RSS, private
working set and device VRAM. Sampling misses peaks between readings. Private
commit is a separate allocation measure; it sometimes increased. Even a
VRAM saving larger than 64 MiB fails the symmetric test. Only 2 of 54 pairs
met both clock thresholds, power and temperature together; **0 of 4 suites**
met the full criteria. CPU selection, memory bandwidth, driver, background
load, context size, sampling and file-backed experts can all change the result.

**Limited memory:** a separate development binary (`6c3487d0…`, not B)
was tested on the same 16/32 GiB machine with 832 GPU experts, 2,321 host
experts, 100 spare slots and 7,087 file-backed experts. In ABBA, 512 tokens
and 226 windows per arm matched; 26.142 → 27.522 tok/s (+5.28%, 145.54 →
145.42 W). Mean private working set rose 11.09 MiB and OS file cache was not
controlled. This did **not** validate operation on an 8 GiB GPU / 16 GiB RAM
computer. The fixed command above exceeds that smaller GPU's budget.

## Running selected regression checks

Use a test build and an idle `sm_86` device. These examples select a subset of the
checks. The original Release validation ran directly linked test programs.

```sh
cmake --preset amperite -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset amperite
ctest --test-dir build --output-on-failure -R '^(qwen4exp_tier_rank_test|hc_fused_parity|dec_gdn_parity_a3b|dec_moe_parity_a3b_ring|qsa_dec_fused_fp16(_split)?_parity|q80_vhead_parity_a3b)$'
python -m unittest serve.tests.test_ram_retry serve.tests.test_config tools.convert.test_lora_head
node --test serve/tests/test_web_shell.cjs
```
