# AmperiteK: long conversations and tool calls

These development checks used the [same laptop, model and toolchain](amperitek-ab.md#builds-and-hardware)
as the original comparison. The context here is **input history**. The 8,192-token
generation in that comparison was **output** from short inputs. Neither rate predicts
the other. Power figures are mean enforced GPU limits, not consumption.
For the subsequent changes to the drafter's read-ahead and the CPU expert queue,
see [decode through a bound slot](amperitek-slot.md).

## What changes when a reply spans several passes?

The server may stop a reasoning pass at its budget, insert a delimiter and continue
the answer. Encoding the entire history again in Python and sending every ID as
decimal text made this boundary expensive. With one text-capable slot, the server
now sends the rendered body with its exact byte boundaries and appends the generated
IDs and delimiters to the engine's handle (`#handle+ids`). This avoids decoding and
re-encoding the reply, including incomplete UTF-8 sequences. The engine checks the
body length, and release of a handle targets its owning process even across a restart.
Multiple slots still match against the complete prompt. Forced tails and embeddings
also keep the full-ID path.

The Qwen4 renderer copies the message dictionaries before normalizing roles and
reasoning. It only reads nested calls and parts. Plain spans and segment cuts share
one UTF-8 offset pass. In the native tokenizer, when every literal is at least four
bytes long, a four-byte prefix chooses a bucket. The full longest-first match still
decides the ID. A cursor follows ordered spans; unordered spans use the general scan.

CPU only: seven synthetic histories and 2,500 randomized inputs matched the old
token IDs, including truncated sequences, special tokens and overlapping spans.
For 159,842 tokens of repeated tool history, median warm native tokenization went
from 26.744 to 0.932 ms. This excludes model execution and is not a decode rate.

## Memory and context switching

After loading and widening any split stages, the host HC8 sources are released.
The device copies remain in use. For a single slot with no configured conversation
tier, the engine checks whether the entire KV image could fit above the RAM floor
before starting speculative allocation. Recycled segments count toward the image.
This does not reserve the estimate or bypass the per-allocation and final admission
checks. A rejected estimate can be retried as memory availability changes.

In a real A → B → A conversation switch, the first conversation went to RAM
(36,403 tokens, 953 MiB), reusing 640 MiB of segments. Restoration reused 36,403
tokens; the next continuation reused 36,405. The four requests ran at
157.86 / 154.72 / 153.41 / 155.07 W. The conversation cache and memory checks
passed 15,524 and 36 assertions respectively.

## Wide QSA selection

The verifier ranks four-cell blocks and emits selected cells in ascending order.
Only the last block can be incomplete. Histogram bins count **cells**, so the
rounded-up weight of a bin divided by four is the exact number of blocks in it.
The first histogram groups positive scores by exponent and four mantissa bits.
An interior bin fixes the top 13 bits; the next byte overlaps five known bits.
If either extreme bin wins, repeat the search over all four bytes of the ordered
key. This covers negative and non-finite inputs. Once a matching prefix fits in
1,024 entries, each entry holds the low 24 bits and the block weight. This only
narrows the search: no approximate scores enter the result.

Each warp records masks for higher and equal keys in its finished histogram.
A block barrier separates the last radix count read from the reuse of that slot
for the output offsets. Each lane then takes a row of masks. A prefix sum of the
two packed counts lets lanes write just the selected blocks, preserving the lower
index on ties. Rows beyond the mask storage are evaluated directly. The scoring
arithmetic is unchanged.

Release `1a337bcfadfaf8f750dc93b02235c9fe8d4fff3d10e726b6fb54ade646bcf95f`:

- The earlier byte-radix version's `qsa_topk_parity --selftest` matched GPU selection and independent
  CPU sorting, including partial blocks, 1,023/1,024/1,025 tied prefixes, non-finite
  values, signed zero, widths 1–8 and the 524,289-cell boundary (157.84 W).
  `qsa_scores_parity 20` matched scores bitwise and 504/504 selections (157.70 W).
- Compute Sanitizer on the wide kernel reported no race hazards at 159,842 cells
  and no memory errors at 524,289 cells (164.05 / 162.99 W). The compiler reported
  36 registers, 37,136 bytes of shared memory, no stack or spills and 13.32 s
  summed across `nvcc --time` phases for `qsa_select.cu`.
- Against the [integrated Release](amperitek-decode.md#integrated-release), all
  23,093,760 verifier logits on the Korean check matched bitwise: maximum absolute
  and relative change zero, no changed picks (160.03 / 156.92 W). This is a short
  numerical check at 5,300 GPU slots, not a long-context logits dump.

Coarse-bin Release `e0c0c29dee4c6db00ef84f10c33d5a69c9591d797466d3083de07ccac6653441`:

- The initial implementation produced matching IDs but Compute Sanitizer caught
  a shared-memory read/write hazard. The results for this build use the barrier
  above. Racecheck over the wide launches at 159,842 cells reported zero hazards
  and warnings (159.07 W); memcheck at 524,289 cells reported zero errors (160.36 W).
- The self-test passed (160.69 W), including the additional negative, large and
  two outer-bin boundary distributions. The scores check matched the GPU reference
  bitwise and all 504 selections (160.90 W). The wide kernel used 40 registers
  and 37,136 bytes of shared memory with no stack or spills; `qsa_select.cu`
  took 7.19 s summed across the compiler phases in this build.
- The frozen-output test linked the same Release kernel (identical instruction
  bytes), exercising widths 1–8 on nine contexts from 2,051 to 262,144 cells.
  All 26,580,960 output bytes matched the earlier selection (164.38 W); SHA-256
  `7d04addb926b11778314a47a8c7ae14d35eabde0ffe0fd92e05d5a5fcd37fc11`.

The same parity harness timed the previous wide kernel and the coarse-bin
Release in ABBA order, 2,000 repetitions per shape with capacity 262,144 and
no active-count argument. Values are rounded to microseconds. Logical GB/s
counts one read per block score plus one write per output ID, divided by the
mean B time. It is not measured memory traffic or a token generation rate.

| Cells / queries | A / B / B / A, µs | Enforced limit, W | B logical GB/s |
| --- | --- | --- | ---: |
| 8,192 / 4 | 15 / 16 / 15 / 16 | 159.90 / 161.49 / 163.43 / 161.69 | 4.23 |
| 65,536 / 4 | 43 / 26 / 22 / 41 | 159.74 / 160.75 / 162.85 / 161.69 | 12.29 |
| 141,365 / 1 | 72 / 35 / 39 / 72 | 160.41 / 161.23 / 161.99 / 161.18 | 4.04 |
| 159,842 / 4 | 84 / 39 / 39 / 85 | 160.45 / 161.38 / 162.45 / 161.39 | 17.24 |
| 159,842 / 8 | 84 / 39 / 39 / 85 | 160.36 / 162.20 / 162.54 / 161.09 | 34.47 |
| 183,118 / 3 | 88 / 43 / 42 / 92 | 161.99 / 162.81 / 162.92 / 161.25 | 13.51 |
| 262,144 / 8 | 123 / 58 / 57 / 130 | 161.50 / 162.59 / 162.09 / 159.26 | 37.61 |

## Independent 4,608-slot validation

Use the [native recipe](amperitek-ab.md) with 4,608 GPU slots, 10 GiB resident
budget (10,239 MiB pinned), text only and the same 10,240 prefill cap. The
Korean logits run compared published K with `e0c0c29d` at 155.61 / 157.04 W:
106 rows × 248,320 logits, zero bit differences, zero maximum absolute and
relative change, identical picks. This short check has a different placement
from the earlier 5,300-slot run.

The original `basalt-bench` ran original Amperite (A) and `e0c0c29d` (B) in
ABBA order. Each cold first pass ran `conv`, `struct`, `prose` in order, with
9,630 IDs and 1,927 windows. Separate untimed `BGEN 0` replays matched all
9,630 IDs across builds; window, confidence and expert counters matched the
timed runs. A timed run does not directly export its IDs.

| Run | IDs/s | ms/window | passes/s | Limit (W) |
| --- | ---: | ---: | ---: | ---: |
| A | 181.245 | 27.573 | 36.268 | 160.77 |
| B | 217.683 | 22.957 | 43.559 | 159.11 |
| B | 221.977 | 22.513 | 44.419 | 160.03 |
| A | 174.124 | 28.700 | 34.843 | 161.34 |
| A pooled | 177.614 | 28.136 | 35.541 | 161.06 |
| B pooled | 219.809 | 22.735 | 43.985 | 159.56 |

The observed change was +23.76% (+20.10%, +27.48%). Conversation was below
target at +16.85% (156.93 / 155.71 W); structure was +26.74% (161.95 /
160.30 W) and prose +21.20% (161.84 / 160.85 W). No pair of individual
fixtures passed all clock, power and temperature checks. Pooled SM and memory
clocks differed by −2.70% and −1.57%. Mean RSS fell 415 MiB and mean device
use fell 145 MiB, but in the second prose pair device use rose 110 MiB on
average and 199 MiB at peak. Both strict control and physical nonincrease
failed. This comparison has no timed K arm.

## Replay method

Run the actual Python `Service`, `ProcessEngine`, native tokenizer and model with
one text slot and a 262,144-token ceiling. Use the same multilingual v3.2 pack,
profile, FP16 KV, MTP 8, 11 pool workers, adaptive swaps 25/1/0.85, 1,024 MiB RAM
reserve, 640 MiB VRAM reserve, 8,192 prefill cap, prompt cache 6, grammar on,
reproducible mode, temperature 0 and seed 42. Keep both internal warm-ups and
one short conversation before timing. Exclude HTTP and UI work.

Each synthetic turn includes a tool call and a multilingual code fragment.
Request Python code, then `read({"path":"src/expiry.cpp"})`, then an explanation
in Korean with C++ boundary tests. Supply the same saved prior answer and tool
result to each engine. No file is opened by the simulated tool. Compare all engine
IDs, event text, call names, arguments, order, cache counts and draft windows;
normalize only the random call ID. The reasoning caps are 192/64/192 and the
output caps are 768/256/768. Generated IDs include reasoning; the server's
delimiters are not counted as model output.

Decode throughput is total generated IDs divided by summed engine decode time.
The pass gap runs from the first pass ending to the next pass's first ID. It
includes admission and any engine work before that ID. Tool completion starts at
request preparation. None of these timings should be added to the decode rate.
Reject runs that spill experts or change placement. Apply the [resource checks](amperitek-ab.md)
to each paired request and pooled results, also sampling the Python server and
the two processes together. Device VRAM includes the desktop.

## 422-turn replay, diagnostic timing disabled

The six cold starts were A (original Amperite), K (published AmperiteK at
`32abbd7e4`), B (byte-radix Release `1a337bcf`), B, K, A. A and K use the corresponding
executables from the [earlier comparison](amperitek-ab.md#builds-and-hardware).
The two B runs are shared by both comparisons. All six ran with 3,264 GPU slots,
12,030 MiB of pinned experts, no file spill and the same 8,192-token chunks.
Before starting each process, require at least 18,100 MiB available RAM and at
most 2,800 MiB used device memory. This shorter history and placement have their
own admission budget; do not pool them with the 571-turn trace.

| Run | IDs/s | Limit (W) | Mean pass gap (ms) | Three requests incl. input (s) |
| --- | ---: | ---: | ---: | ---: |
| A | 89.060 | 155.50 | 281.35 | 50.513 |
| K | 109.841 | 157.69 | 275.65 | 47.305 |
| B | 113.292 | 157.70 | 71.57 | 46.355 |
| B | 108.985 | 158.24 | 71.56 | 47.411 |
| K | 113.439 | 158.83 | 242.56 | 46.589 |
| A | 92.041 | 158.89 | 300.38 | 50.202 |

| Request | Input / reused | IDs / windows per run | A / K / B IDs/s | Limits (W) |
| --- | ---: | ---: | ---: | ---: |
| Code | 103,576 / 397 | 768 / 255 | 100.560 / 126.742 / 124.616 | 156.98 / 158.82 / 158.30 |
| Tool | 104,375 / 103,572 | 41 / 9 | 66.225 / 88.334 / 86.957 | 157.28 / 159.49 / 158.05 |
| Explanation | 104,483 / 104,371 | 752 / 342 | 83.673 / 100.773 / 101.398 | 157.28 / 157.69 / 157.70 |
| Pooled | | 1,561 / 606 | 90.526 / 111.611 / 111.097 | 157.15 / 158.25 / 157.97 |

All six runs matched exactly on the compared outputs and counters. At the pooled
limits above, A / K / B took 28.455 / 23.079 / 23.186 ms per window and reached
35.143 / 43.329 / 43.129 passes/s. B was +22.72% against A (+27.21% and +18.41%)
and −0.46% against K (+3.14% and −3.93%). The shorter pass gaps did not establish
an incremental decode gain. The mean tool completion was 1.832 / 1.676 / 1.646 s
at the tool limits above. This call has only nine windows. For code, the initial
read dominates: time to first ID was 30.629 / 30.555 / 30.905 s at the code limits.

| During decode, MiB (sample mean / maximum) | A | K | B |
| --- | ---: | ---: | ---: |
| Server + engine RSS | 15,781 / 16,671 | 16,000 / 16,630 | 15,295 / 15,608 |
| Server + engine private working set | 3,417 / 3,941 | 3,408 / 4,049 | 2,786 / 2,853 |
| Server + engine private commit | 16,290 / 16,763 | 16,028 / 16,633 | 15,557 / 15,753 |
| Device VRAM | 15,029 / 15,115 | 14,918 / 15,114 | 14,792 / 14,876 |

**Neither comparison passed every control or the per-case physical nonincrease
test.** Large savings also fail the symmetric ±64 MiB test. In the first pair,
B's explanation had 147 MiB higher mean combined RSS than A despite a 416 MiB
lower private working set. Its tool request had 23 MiB higher combined RSS and
15 MiB higher device use than K. The Python server alone also had small increases.
The last K and A processes logged up to 944 and 752 MiB of speculative KV storage;
neither B did. This variation makes a fixed memory saving hard to infer. GPU
memory clocks differed by up to 27% on a short tool call. No clocks or power
limits were locked and no pairs were selected by observed speeds.

## 422-turn repeat with coarse bins

The next six starts repeated the preceding protocol, now with `e0c0c29d` as B.
All IDs, events, tool arguments, counts and window totals matched across the
six starts and the preceding replay. The code, tool and explanation reads used
8,192-, 1,024- and 256-token chunks respectively. The two baselines moved by
several percent between experiments. Only compare builds within the same series.

| Run | IDs/s | Limit (W) | Mean pass gap (ms) | Three requests incl. input (s) |
| --- | ---: | ---: | ---: | ---: |
| A | 95.040 | 156.08 | 245.13 | 48.635 |
| K | 120.010 | 157.39 | 261.79 | 45.177 |
| B | 122.771 | 159.15 | 69.93 | 43.969 |
| B | 121.808 | 159.44 | 69.51 | 44.082 |
| K | 125.817 | 160.68 | 225.29 | 42.935 |
| A | 99.370 | 160.65 | 244.30 | 46.657 |

| Request | A / K / B IDs/s | Limits (W) | B vs A | B vs K |
| --- | ---: | ---: | ---: | ---: |
| Code | 109.006 / 138.105 / 137.914 | 158.81 / 158.76 / 159.87 | +26.52% | −0.14% |
| Tool | 62.845 / 92.582 / 91.314 | 158.15 / 159.04 / 159.86 | +45.30% | −1.37% |
| Explanation | 89.856 / 112.184 / 111.452 | 157.94 / 159.19 / 158.79 | +24.03% | −0.65% |
| Pooled | 97.157 / 122.845 / 122.288 | 158.33 / 158.99 / 159.30 | +25.87% | −0.45% |

At those pooled limits A / K / B took 26.513 / 20.969 / 21.064 ms per window
and reached 37.717 / 47.690 / 47.474 passes/s. The paired changes were +29.18%
and +22.58% against A, +2.30% and −3.19% against K. Mean pass gaps fell from
243.54 ms for K to 69.72 ms for B, but the three requests together took 44.06
and 44.03 seconds. Tool completion took 1.810 / 1.594 / 1.543 seconds at the
tool limits. There was no demonstrated decode improvement over K.

| During decode, MiB (sample mean / maximum) | A | K | B |
| --- | ---: | ---: | ---: |
| Server + engine RSS | 15,552 / 15,787 | 15,442 / 15,732 | 15,401 / 15,951 |
| Server + engine private working set | 3,199 / 3,267 | 3,145 / 3,212 | 2,785 / 2,852 |
| Server + engine private commit | 16,050 / 16,285 | 15,756 / 15,955 | 15,525 / 15,742 |
| Device VRAM | 14,997 / 15,106 | 14,908 / 14,968 | 14,915 / 14,969 |

Both comparisons failed the controls and the per-case physical nonincrease
test. B's peak combined RSS exceeded K's by 219 MiB overall and 624 MiB on
one paired tool request. B's mean device use exceeded K's by 7 MiB. No run
logged speculative KV storage. The largest memory-clock difference against K
was 14.58% on the nine-window call. No thermal slowdown time accrued.

All twelve starts across the two series had five checkpoints plus a save
buffer (379 MiB). Only 37 of 1,456 lendable GPU slots had a second copy in
RAM. In a separate diagnostic the tool request borrowed 356 slots and read
319 experts from the file mapping to refill them (538 MiB, 160.42 W). Zero
file reads **during decode** does not imply zero mapped pages after this
transfer. Reclaiming the whole mapping during warm-up changed the checkpoint
allocation, so that diagnostic was excluded from performance comparisons.

## Separate 571-turn profile

At 3,120 slots and 12,286 MiB pinned, a CUDA graph node trace with diagnostic
timing enabled covered 687 windows of 140,379–141,286 input tokens (158.77 W).
Exclusive time per window was 3.610 ms in the expert combine including waits,
2.010 ms in paired dense projections, 1.896 ms in the draft small Q8_0 operation,
0.644 ms in wide selection and 0.482 ms in block scoring. These are portions
of a traced 24.919 ms/window. The profiler adds launch overhead and diagnostic
timing changes eviction submission. This is for locating costs only.
