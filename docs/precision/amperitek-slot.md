# AmperiteK: decode through a bound slot

These development checks use the [long-conversation replay](amperitek-turns.md#replay-method)
and the [same laptop and multilingual model](amperitek-ab.md#builds-and-hardware).
Power figures are mean enforced GPU limits. Diagnostic timings isolate a cause;
only uninstrumented runs in the same boot and with matching placement are paired.

## Reading the right PLE rows

Qwen4 hashes each new token with its two predecessors to look up rows in the
PLE embedding table. During drafting the CPU can request those rows before
the GPU needs the next verification window. A prompt read restores the main
session on the drafter. The verifier can still be bound to a slot view, so
entering the same slot again need not rebind it. Prefetch then uses stale
history. The verifier rejects a mismatched read and fetches its own keys.

The solo MTP path now selects the verifier's current view immediately before
drafting, using the main session when no view is bound. The deferred commit
has already advanced the view's history. This affects which rows are requested
early, not what the verifier accepts. The gather still checks the keys.

| 422-turn diagnostic | Windows reusing prefetch / 606 | Mean / median gather, µs | First layer pending, µs | Limit (W) |
| --- | ---: | ---: | ---: | ---: |
| Before | 5 | 706.86 / 740.05 | 565.31 | 157.61 |
| Bound view | 598 | 13.42 / 5.40 | 84.85 | 158.26 |

The new counts were 251/255 on code, 8/9 on the tool call and 339/342 on the
Korean explanation. First-layer pending measures the GPU polling for CPU work,
with zero assigned when the first poll succeeds. The gather and GPU wait overlap.
The two diagnostics had different startup buffers; their times cannot be
subtracted from an uninstrumented decode time.

## File hints for CPU experts

The host used to enqueue file read-ahead even when the requested experts
already had RAM copies. An all-resident request now creates no worker and
takes no queue lock. The first version (`910c43f2`) skipped resident IDs up
to the first file miss. The subsequent build (`cd2adaeb`) checks the entire
request on the caller, which owns the residency table. It queues only valid
file misses in input order. The worker reads the fixed file layout even if
placement changes in the next window. Closing the source drops queued hints
and waits for in-flight hints before unmapping. This does not change expert
selection, promotion, work splitting or arithmetic.

Deferred uploads and CPU workers can both look up a blob. The total lookup
count now uses relaxed atomics like the file count. It publishes no data.
A two-thread check of 16,384 lookups per thread lost counts before the
change and passed after it, including the byte count and reopen checks.

In a separate diagnostic the median CPU plan time per layer was 5 µs in the
original trace and 1 µs with the hint change (158.09 / 158.08 W). Across
24,240 layers the job shapes matched, including 74,779 jobs and 95,452 CPU
entries. These figures do not measure end-to-end throughput.

## Long-context numerical check

The published Release `d8417e9b` and the combined Release
`910c43f20adc6ea1aa150673f0acdf0d4b321ab5d30e69ad0817692c50ee1cf6`
ran the 422-turn fixture with `--diag-logits` and no diagnostic timing. Mean
enforced limits over the three measured requests were 156.63 and 158.30 W.
Both used 3,264 GPU slots, 12,030 MiB pinned and 37 RAM copies in the 1,456
lendable slots. Relative to the [replay method](amperitek-turns.md#replay-method),
set `--vram-reserve-mib 1792 --checkpoint-pool-mib 379` on both builds.
The actual pool held four checkpoints plus a save buffer (316 MiB). Both
used separate 1.41 and 0.43 GiB buffers and the same four cache loans
(tokens / chunk: 8,192 / 8,192; 103,175 / 8,192; 799 / 1,024; 108 / 256).
An earlier dump pair with different final loans was excluded.

All **529,914,880 FP32 logits** were finite and bitwise equal, with zero
maximum absolute or relative difference and no changed picks. Each file
contained 2,134 rows × 248,320 values (2,119,659,520 bytes), SHA-256
`87d1e9398d56b5ad4589e885147e1cf3b23c2466f29535fa84a6b6040c6c3bbd`.
The seven passes accounted for 37, 92, 268, 692, 56, 239 and 706 rows,
including admission and rejected drafts. The other 44 rows match the short
prompt reads through the verifier in all four layer traces: 3, 16, 3, 0, 3,
3 and 16 before the respective passes. The first two passes are warm-up.
The three subsequent requests matched on 1,561 generated IDs, 606 windows,
stream events, tool arguments and routing counters. This is an identity
check against the published build, not an independent BF16 quality score.

## 422 turns, decode timing disabled

The next six cold starts used the same placement and options as the dump pair,
without `--diag-logits`. A is original Amperite, K the published build and B
`910c43f2`. The two B runs are shared. All six ran in the same boot and matched
each other and the dump pair on input, reuse, IDs, events and counters. Each
ran code, tool and explanation in order. The gap covers the two transitions
from reasoning to answer. Elapsed time includes input processing.

| Run | IDs/s | ms/window | Limit (W) | Gap (ms) | Elapsed (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 94.139 | 27.363 | 160.20 | 284.57 | 48.322 |
| K | 123.711 | 20.822 | 160.34 | 234.69 | 43.696 |
| B | 119.997 | 21.467 | 160.07 | 70.84 | 44.954 |
| B | 119.608 | 21.536 | 158.77 | 70.59 | 44.874 |
| K | 114.390 | 22.519 | 159.19 | 226.44 | 46.840 |
| A | 91.376 | 28.190 | 159.36 | 307.00 | 50.298 |

| Request | A / K / B IDs/s | Limits (W) | B vs A | B vs K |
| --- | ---: | ---: | ---: | ---: |
| Code | 104.656 / 135.222 / 131.781 | 159.94 / 159.76 / 159.50 | +25.92% | −2.54% |
| Tool | 56.180 / 93.543 / 87.785 | 160.80 / 160.94 / 160.00 | +56.26% | −6.16% |
| Explanation | 85.801 / 107.209 / 111.656 | 159.57 / 159.65 / 159.31 | +30.13% | +4.15% |
| Pooled | 92.737 / 118.868 / 119.802 | 159.78 / 159.75 / 159.42 | +29.18% | +0.79% |

At the pooled limits A / K / B took 27.777 / 21.670 / 21.501 ms per window
and reached 36.002 / 46.146 / 46.509 passes/s. B's two comparisons against A
were +27.47% and +30.90%; against K they were **−3.00% and +4.56%**. The
direction against K changed. The first code ID took 30.016 / 29.834 / 30.097 s.
Despite B's slower tool decode than K, the complete tool event arrived at
1.891 / 1.660 / 1.550 s at the tool limits above. This request has just nine
windows. Its first-ID times were 1.186 / 1.169 / 1.131 s.

| During decode, MiB (sample mean / maximum) | A | K | B |
| --- | ---: | ---: | ---: |
| Server + engine RSS | 16,697 / 17,649 | 16,250 / 16,803 | 15,911 / 16,863 |
| Server + engine private working set | 3,745 / 4,376 | 3,736 / 4,145 | 2,718 / 2,786 |
| Server + engine private commit | 16,546 / 17,375 | 16,489 / 16,857 | 15,493 / 15,754 |
| Device VRAM | 14,131 / 14,258 | 14,045 / 14,113 | 14,077 / 14,195 |

Neither comparison passed all controls or physical nonincrease. Even the
first B vs A pair had 284 MiB higher mean combined RSS. B's two private working
sets differed by only 1 MiB on average, yet combined RSS differed by 1,364 MiB.
The RAM guard reclaimed mapped pages in all six runs; paging was variable.
Device use includes the desktop. Relative to K, B's memory clock was 2.16%
higher overall but up to 15.49% lower on a tool call. It switched among
6,001, 7,001 and 8,001 MHz. Cumulative thermal time did not advance, but the
hardware thermal event bit was set in 75 / 34 / 25 samples. These observations
do not establish a controlled incremental speedup.

## File-backed numerical check

The original executable accepts the logit flag but does not dump rows for this
model's solo server path. A diagnostic link against the original libraries added
only a dump after verification. The unmodified original (147.85 / 147.31 W for
Korean / Python) and the dump build (152.09 / 152.47 W) agreed on 128 generated
IDs, 54 windows, draft confidence, expert counters and 18,003 file lookups.

The combined candidate `c59572f6` (151.52 / 152.64 W) and the caller-filtered
file-hint build `0635f5d1` (152.45 / 152.87 W) each matched the dump build
bitwise on 182 rows × 248,320 FP32 logits, including rejected proposals. Maximum
absolute and relative differences were zero and all picks matched. All dumps
had SHA-256 `4bcbdcc18ab2e54c03f76f021513b2ca586667f6f24f6f48d4d6f0b5e4dd92ca`.

The subsequent counter fix (`fd46d60d`, 147.86 / 147.20 W) and a diagnostic
build batching up to 16 file hints (`4bff2b19`, 149.26 / 146.88 W) matched
the same hash, all 128 IDs and routing counts. These two checks used an
8,320 MiB device reserve instead of 8,892 MiB, with the same actual tiers.
They are identity checks only. In separate instrumented replays, batching
started hints earlier but did not consistently reduce Python decode time.
The engine retains single-expert advice.

This used 832 GPU slots, 2,321 RAM experts plus 100 spares, and 7,087 experts
backed by the file. The process working set was capped below 10 GiB and total
sampled device use stayed below 8 GiB. This does not cap the OS file cache on
the 32 GiB host or reproduce a physical 8 GiB GPU / 16 GiB RAM machine. These
dump runs are not speed tests.

## File-backed generation

At the same restricted placement, separate cold starts ran Korean and then
Python, 128 generated IDs each, in original / `910c43f2` / `910c43f2` / original
order. Each arm produced 512 IDs in 226 windows with 64,848 file lookups.
IDs and counters matched. A lookup need not cause a disk read.

| Request | Original / candidate IDs/s | Limit (W) |
| --- | ---: | ---: |
| Korean | 25.269 / 28.451 | 152.16 / 152.89 |
| Python | 19.873 / 20.606 | 152.33 / 152.56 |
| Pooled | 22.249 / 23.901 | 152.25 / 152.70 |

The pooled change was +7.43% (+6.57%, +8.31%), below target. At the pooled
limits, window time was 101.825 / 94.785 ms and throughput 9.821 / 10.550
passes/s. Mean RSS, private working set and device use fell by 72, 215 and
77 MiB. But one Python pair used 72 MiB more private working set on average
and the memory clock differed by −4.50% overall. Neither the per-request
memory test nor the environmental controls passed.

## Independent native check of the caller-filtered build

Release `cd2adaeb14ec8959232b207cc17b092c7df826aafaae33d0a6ebfaf7331ec9b4`
used the [4,608-slot recipe](amperitek-turns.md#independent-4608-slot-validation).
In the separate Korean dump, published K and this build matched all 26,321,920
logits and picks in 106 rows, with zero maximum absolute and relative difference
(158.04 / 154.78 W). In the timed native run below A is original Amperite,
B this build. Each arm ran 19,260 IDs in 3,854 windows. The untimed replay
matched all 9,630 IDs between builds and reproduced the timed runs' window,
confidence and cache counters.

| Run | IDs/s | ms/window | passes/s | Limit (W) |
| --- | ---: | ---: | ---: | ---: |
| A | 183.931 | 27.170 | 36.805 | 160.90 |
| B | 241.030 | 20.734 | 48.231 | 162.88 |
| B | 239.672 | 20.851 | 47.959 | 162.69 |
| A | 186.445 | 26.804 | 37.308 | 163.10 |
| A pooled | 185.179 | 26.987 | 37.055 | 161.99 |
| B pooled | 240.349 | 20.792 | 48.095 | 162.78 |

The pooled change was +29.79% (+31.04%, +28.55%). Conversation, structure
and prose changed by +29.80%, +30.82% and +26.74% (limits 157.67 / 159.16,
163.05 / 163.88 and 162.47 / 162.53 W). Mean RSS, private working set and
device use fell by 416, 417 and 45 MiB. One conversation pair used 79 MiB
more device memory on average and 114 MiB more at peak. Pooled SM and memory
clocks differed by −2.90% and −5.58%, with 40 / 19 thermal event samples.
Neither strict control nor physical nonincrease passed. The difference from
the earlier 4,608-slot series cannot be attributed to the file-hint change:
the two series were not interleaved, and neither timed the published build.

## 571 turns, decode timing disabled

The same `cd2adaeb` build ran the [tool replay](amperitek-turns.md#replay-method)
with original Amperite (A) and published AmperiteK (K). Use `--expert-cache 3120
--resident-budget-gib 12 --vram-reserve-mib 384 --checkpoint-pool-mib 379`,
without `--decode-timing`. At 1,024 and 640 MiB reserve some starts borrowed
cache slots for the warm-up while others did not. Both series were discarded.
The 384 MiB setting is specific to this test. All six starts in the new series
ran in one boot and matched on:

- 12,286 MiB pinned, 44 RAM copies in 1,456 lendable slots, four checkpoints
  and one save buffer (316 MiB). Separate buffers were 2.40, 1.41 and 0.43 GiB;
  the loans were 139,978 / 7,936 and 108 / 256 tokens / chunk.
- Inputs / reused tokens: 140,379 / 397 for code, 141,178 / 141,146 for the
  tool and 141,286 / 141,174 for the explanation.
- All 1,561 generated IDs, 687 windows, draft and expert counters, stream
  events and `read({"path":"src/expiry.cpp"})` arguments per start. This was
  an ID check; the [long-context logit dump](#long-context-numerical-check)
  above used a different build at 422 turns.

| Run | IDs/s | ms/window | Limit (W) | Gap (ms) | Elapsed (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 94.135 | 24.138 | 161.42 | 277.57 | 58.912 |
| K | 116.665 | 19.476 | 161.01 | 242.40 | 55.527 |
| B | 123.877 | 18.342 | 161.37 | 83.76 | 54.320 |
| B | 125.111 | 18.161 | 161.24 | 76.63 | 54.207 |
| K | 117.566 | 19.327 | 161.03 | 246.39 | 55.586 |
| A | 94.430 | 24.062 | 161.33 | 282.47 | 58.849 |

| Request | A / K / B IDs/s | Limits (W) | B vs A | B vs K |
| --- | ---: | ---: | ---: | ---: |
| Code | 99.921 / 122.612 / 132.781 | 161.17 / 160.88 / 161.48 | +32.89% | +8.29% |
| Tool | 77.954 / 117.143 / 117.596 | 161.66 / 162.53 / 162.12 | +50.85% | +0.39% |
| Explanation | 90.118 / 111.984 / 117.382 | 161.55 / 161.07 / 161.10 | +30.25% | +4.82% |
| Pooled | 94.283 / 117.114 / 124.491 | 161.37 / 161.02 / 161.30 | +32.04% | +6.30% |

At the pooled limits A / K / B took 24.100 / 19.402 / 18.252 ms per window
and reached 41.494 / 51.542 / 54.789 passes/s. Both pairs improved against
A (+31.59%, +32.49%) and K (+6.18%, +6.42%). The tool request alone had only
eight windows; its two changes against K were −1.53% and +2.35%. Its first ID
took 465 / 340 / 299 ms and the complete tool call 952 / 674 / 614 ms at the
tool limits above. The first code ID took 40.503 / 40.592 / 40.545 s. Elapsed
time for all three requests averaged 58.880 / 55.557 / 54.264 s including reads.

| During decode, MiB (sample mean / maximum) | A | K | B |
| --- | ---: | ---: | ---: |
| Server + engine RSS | 18,039 / 18,132 | 17,974 / 18,106 | 17,505 / 17,695 |
| Server + engine private working set | 3,303 / 3,513 | 3,236 / 3,487 | 2,765 / 2,839 |
| Server + engine private commit | 16,542 / 16,857 | 16,431 / 16,823 | 16,000 / 16,236 |
| Device VRAM | 15,152 / 15,222 | 15,081 / 15,151 | 15,092 / 15,151 |

Both comparisons failed strict controls and physical nonincrease. Against A
the server alone used 1.3 MiB more RSS in one tool pair. Against K the second
pair used 22 MiB more device memory on average and 31 MiB more at peak.
Device use includes the desktop. B's pooled memory clock was 1.65% higher
than K's and its SM clock 3.36% lower than A's. Thermal event counts were
38 / 19 / 26 despite zero changes in cumulative thermal time. The observed
gain cannot be attributed solely to the code.
