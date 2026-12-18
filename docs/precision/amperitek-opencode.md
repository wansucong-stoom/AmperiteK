# AmperiteK: OpenCode CLI development checks

These checks used OpenCode 2.5.1 over streaming HTTP on the [same laptop and
multilingual v3.2 pack](amperitek-ab.md#builds-and-hardware). They include an
actual file read, unlike the [server replays](amperitek-slot.md). The rates
below predate the [mixed-size RAM fix](#ram-reclamation). Neither timed
series met all environmental and memory controls.

## Workload and placement

Each start used the matching Python server and engine. A is local Amperite
based on `b598e89e6`, K is AmperiteK `32abbd7e4` and B is the build with the
[file lookup counter fix](amperitek-slot.md#file-backed-numerical-check).
The binaries were measured before committing the changes.

| Engine | Executable SHA-256 |
| --- | --- |
| A | `b928b50dede930449b4dc8716e5aeab098692c404594c111ef174883e8047326` |
| K | `d8417e9b29b97650c4feddf65179089528d679f300aa4602d05e549176712112` |
| B | `fd46d60d02bc77bf5e2962be3e64a94155e653c66af334c27a41a661d2b44ad3` |

```text
basalt --serve --model PACK --gpu 0 --max-context 262144 --max-running 1
  --kv fp16 --ple-io direct --drafter mtp --spec 8 --resident-budget-gib 11.75
  --ram-reserve-mib 1024 --expert-profile data/profiles/qwen4exp-40x256.prof
  --expert-cache 3264 --adapt-swaps 25 --adapt-every 1 --adapt-decay 0.85
  --prefill-cpu-share 0.60 --pool-workers 11 --prompt-cache 6 --grammar on
  --reproducible --prefill 8192 --vram-reserve-mib 1536 --checkpoint-pool-mib 379
```

The check required at least 18,100 MiB available RAM and at most 2,800 MiB
idle VRAM before loading. Each timed start reported 3,264 GPU slots, 12,030
MiB of pinned experts, no file-only experts, 37 RAM copies in 1,456 lendable
slots, four checkpoints and a save buffer (316 MiB total). The separate
buffers (1.41, 0.59 and 0.59 GiB) and loan sizes matched. No timed request
returned experts or required a file lookup.

After a short warm-up, `opencode run --standalone --format json --archived`
ran three tasks in an isolated project: a Korean laptop borrowing guide, a
Python TTL cache after 2,880 synthetic log lines, then a C++ review in the
same session as the cache. Temperature was zero, seed 42, reasoning high.
Output/reasoning budgets were 1,024/128 for Korean and 1,536/192 for the
long requests. Only `read` on `src/expiry.cpp` was allowed.

| HTTP request | Input | Reused | Generated IDs | Windows |
| --- | ---: | ---: | ---: | ---: |
| Korean | 829 | 0 | 530 | 324 |
| Python | 103,400 | 0 | 1,520 | 426 |
| Automatic continuation | 104,979 | 104,935 | 951 | 302 |
| Generate `read` | 106,015 | 105,929 | 107 | 28 |
| Review after tool result | 106,249 | 106,121 | 1,399 | 416 |

All ten timed runs matched on prompts, generated IDs, tool arguments, output
and counters. Only random tool call IDs were normalized in requests. Each
run had 4,507 IDs (SHA-256 of concatenated little-endian uint32 IDs:
`c03ed3b2a58007d51ee6c7f7ef662963c797b1e0ef8f49a32fd1c9b408c00b52`),
1,496 windows and 71.384% draft acceptance. The review returned the marker
from the file. The Python continuation restarted a partially written test.
Output identity does not establish code correctness or full-logit identity.

## Timings in run order

Each row started a new engine. The recheck discarded a full K workload
before K → B → B → K. Power is the mean enforced GPU limit during decode.
Clocks and power limits were left automatic. CLI time sums the three CLI
invocations including prefill, tools and continuation, excluding engine load
and warm-up. Decode excludes prefill and gaps between passes.

| Series | Run | Limit (W) | Decode (s) | IDs/s | CLI (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Initial | A | 155.99 | 43.1021 | 104.566 | 81.586 |
| | K | 156.69 | 33.3253 | 135.243 | 71.204 |
| | B | 160.15 | 30.9755 | 145.502 | 66.845 |
| | B | 160.08 | 31.1733 | 144.579 | 67.548 |
| | K | 160.32 | 31.5527 | 142.840 | 67.713 |
| | A | 160.61 | 41.0611 | 109.763 | 78.064 |
| Recheck | K (excluded warm-up) | 155.39 | 34.1312 | 132.049 | 75.088 |
| | K | 157.61 | 32.7870 | 137.463 | 72.855 |
| | B | 160.20 | 31.0180 | 145.303 | 68.463 |
| | B | 159.70 | 30.8397 | 146.143 | 68.924 |
| | K | 160.15 | 31.9096 | 141.243 | 69.658 |

Rates pool IDs over decode seconds within each series. The gap is the
mean time from reasoning end to the next pass's first ID on long prompts,
not the time to issue another HTTP request.

| Series | Engines | Limits (W) | IDs/s | ms/window | Windows/s | Gap (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Initial | A / K / B | 158.23 / 158.43 / 160.11 | 107.101 / 138.938 / 145.039 | 28.129 / 21.684 / 20.772 | 35.550 / 46.117 / 48.143 | 190.45 / 177.48 / 65.38 |
| Recheck | K / B | 158.86 / 159.95 | 139.327 / 145.722 | 21.623 / 20.674 | 46.247 / 48.369 | 184.78 / 70.63 |

Initially B gained 35.42% over A and 4.39% over K. The K comparison varied
from +7.59% to +1.22%; the forward power limits differed by 3.46 W. In the
recheck B gained 4.59% over K (+5.70%, +3.47%). At the recheck limits the
gap fell 61.78% but CLI time fell only 3.60%. The first Python request took
29.32 / 29.28 s to its first engine ID (158.89 / 160.16 W during decode).

## Original vs AmperiteK

The [README comparison](../../README.md#amperite-vs-amperitek) uses only the
initial A → K → B → B → K → A series. At mean enforced GPU limits of
158.23 / 158.43 / 160.11 W, the mean decode times for 4,507 IDs were
42.0816 / 32.4390 / 31.0744 s. B's **35.42% higher throughput** than A
corresponds to **26.16% less decode time**. All three used 1,496 windows
per run. The main difference was time per window, not tokens per window.

| Initial series, MiB (mean / sampled peak) | Amperite A | K `32abbd7e4` | K binary `fd46d60d…` (B) |
| --- | ---: | ---: | ---: |
| Combined RSS | 16,777.11 / 17,703.64 | 17,227.14 / 17,648.21 | 16,639.16 / 17,612.87 |
| Combined private working set | 3,685.89 / 4,349.56 | 3,305.69 / 4,107.16 | 2,724.57 / 2,820.35 |
| Device VRAM | 14,349.49 / 14,737.55 | 14,251.48 / 14,656.89 | 14,240.60 / 14,648.83 |

Pooling hides a reversal. In the first A/B pair, B's mean combined RSS was
326.31 MiB higher (155.99 → 160.15 W). In the reverse pair it was 632.44 MiB
lower (160.61 → 160.08 W). B's pooled SM and memory clocks were 2.65% and
4.41% below A's. Thermal events appeared in 186/1,466 A and 79/1,069 B
samples. The measurements do not establish equal-resource performance.

The separate K/B recheck below had no original Amperite run. Neither
series includes the later [MTP copy experiment](amperitek-copy.md).
Its edit-only gains cannot be added to the original comparison.

## Memory and controls

Windows process and device samples were taken about every 50 ms. Combined
figures add the engine and server at the same instant, excluding the CLI.
RSS includes mapped files and may count shared pages twice. Private commit
is not physical RAM. NVML covers the whole device, including the desktop.

| Recheck during decode, MiB (mean / sampled peak) | K | B |
| --- | ---: | ---: |
| Combined private working set | 3,043.97 / 3,176.79 | 2,839.64 / 2,969.46 |
| Combined RSS | 15,249.12 / 15,736.28 | 15,058.57 / 15,436.12 |
| Combined private commit | 15,336.53 / 16,012.11 | 15,135.14 / 15,788.16 |
| Device VRAM | 13,647.96 / 14,095.03 | 13,718.79 / 14,254.48 |

The controls required differences within 3 W, 3 °C, 2% SM clock, 1.5%
memory clock and 64 MiB for memory means and peaks including private commit,
with no thermal flags or increase in cumulative thermal time. The separate
physical test required no rise in mean or peak RSS or private working set
for either process or their sum, or in device VRAM. Both tests checked the
pooled result, individual requests and both run directions.

In the recheck, mean device VRAM changed by +156.73 and −16.77 MiB in the
two directions. Forward `read` RSS rose 21.38 MiB despite a lower pooled RSS.
The forward memory clock differed by −1.81%. Thermal flags appeared in
56/1,050 K samples and 84/1,001 B samples despite zero cumulative increase.
Neither direction was dropped or clock-corrected.

Separate instrumented builds (158.52 / 157.12 W during HTTP processing)
matched at **all 1,496 corresponding windows** on WDDM LOCAL and NON_LOCAL,
device VMM, direct `cudaMalloc` and the allocation high-water mark. LOCAL
averaged 11,613.102 MiB and peaked at 12,192 MiB; VMM plus direct allocations
averaged 11,239.866 MiB and peaked at 11,818.765 MiB. These views overlap.
K warned of low RAM but returned no experts and had no file lookups. These
runs were used only for allocation checks. They cannot attribute the timed
device-wide difference or capture every transient or driver allocation.

## RAM reclamation

An earlier recheck was excluded in full. During B's Python prefill, OS
available RAM fell from 4,155 to 218 MiB while combined private working set
grew by about 9 MiB. The guard returned 1,792 MiB of experts. B recorded
139 file lookups and first differed at Python ID 66 (K `32002`, B `11639`;
run limits 158.18 / 157.09 W). The run completed. The cause of the first
difference is unknown: the runs did not match on memory pressure or expert
residency. [Reproducible mode](../configuration/diagnostics.md) does not
disable the RAM guard.

Separately, in a mixed-size v8 layout an expert can move while its old RAM
piece is unmapped. Restoring that place at the layer maximum could let the
next swap overwrite its neighbor. The [fix](../../src/core/expert_source.cpp)
uses the saved slot capacity or the expert's exact size, including any
unused tail when checking overlap. The [host VMM regression](../../tests/core/file_expert_source_test.cpp)
failed before the fix and passed afterward. It checks oversized rejection,
neighbor data and capacity after a smaller occupant. The timed NVFP4 pack
had uniform expert sizes, so this is not evidence for the token divergence.

The Python server suite passed 221 tests and skipped four template checks.
All four then passed with the actual Qwen4 template, for 225 passes in total.
