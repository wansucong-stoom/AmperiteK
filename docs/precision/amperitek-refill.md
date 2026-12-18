# AmperiteK: restoring experts after prefill

`--exp idle_flow=1` is an opt-in experiment for `qwen4exp`. It targets the
pause between reading a prompt and generating the first token. It is off
by default. The [two experiment settings](../../README.md#qwen4-experiments)
can be used independently.

## What happens on a request

Prefill can borrow expert slots for temporary GPU buffers. Before decoding,
the engine restores the weights that belong in each borrowed slot. Directly
submitting copies from a memory-mapped model can leave the GPU waiting
while the host brings pages back into memory.

The experiment applies to synchronous returns after the read and its
consumers have drained, with one GPU and one serving slot. It reuses the
prefill pool. It leaves asynchronous, peer and split returns alone.

1. Keep direct copies if the pool is unavailable, any buffer is pageable,
   the RAM guard signals pressure, or available RAM above the reserve is
   less than twice the current slot's KV allocation. The KV check estimates
   headroom for two conversations. It cannot predict future cache admissions.
2. Consider staging when file-backed weights account for at least 256 MiB
   and at least half the bytes to restore. Time the first 32 required
   file-backed submissions. Switch only if their rate is below 10 GB/s
   and at least 128 MiB of file-backed weights remain. The rate includes
   host submission overhead.
3. Reuse six existing readers, or eight for large transfers with a large
   enough queue. Refill in batches bounded by existing job and readiness
   storage. The serving thread preserves slot order. A reader waits for
   the previous transfer from its buffer before writing to it.

The engine publishes restored slots only after synchronization succeeds.
On a submission failure it stops the readers, drains outstanding work and
retries once with direct copies if the drain succeeds. A failed drain,
retry, final synchronization or residency upload blocks further use of the
affected engine. If the log reports `expert recovery incomplete`, restart
that engine. Remove `idle_flow=1` before restarting to disable the experiment.

## Integrated build

The Windows Release build of [67ce5b76128b](https://github.com/wansucong-stoom/AmperiteK/tree/67ce5b76128b8bc6a34e72e42ba3505e7c767215)
was tested with the four-conversation setup below. Its SHA-256 was
`a4143b28b9f0292654f5be0d478581ae25fe89c7f1ee4ce7a03278e3a7ca91cd`.
Here A and B use **the same executable**. A sets `mtp_copy=1`; B sets
`mtp_copy=1,idle_flow=1`. Limits are mean enforced GPU power limits.

| Order | Elapsed s / limit W | Decode ms / limit W |
| --- | --- | --- |
| A | 32.940 / 153.16 | 1990.0 / 155.05 |
| B | 30.961 / 155.42 | 1948.8 / 156.87 |
| B | 31.036 / 155.21 | 1953.6 / 156.79 |
| A | 32.861 / 155.21 | 1948.1 / 155.86 |
| B | 31.122 / 155.57 | 2086.8 / 156.76 |
| A | 32.911 / 156.34 | 2083.3 / 157.27 |
| A | 32.860 / 155.71 | 2042.9 / 156.76 |
| B | 31.190 / 155.57 | 2036.2 / 156.63 |

All four pairs finished sooner with B. Mean elapsed time fell from
32.893 to 31.078 s (155.10 / 155.44 W). Each arm generated 1,812 tokens
in 296 verification windows, taking 8.0643 / 8.0254 s of decode time
(224.69 / 225.78 tok/s, 156.26 / 156.76 W). The return request arrived
late in one A run, so its queue delay is excluded from the comparison.
Short decode windows sometimes fell between sensor samples. The private
working set of the engine and server rose by 10.16 MiB on average, while
combined RSS fell by 2,749 MiB. Device VRAM rose by 1.75 MiB on average
with equal sampled peaks. File-page reclamation, clocks and thermal
limits differed. The small decode difference is inconclusive.

All 48 response checks passed. A separate diagnostic replay compared
159,669,760 FP32 verifier logits bit for bit with the option off and on
(154.94 / 150.92 W). Both matched the previous executable's recording.
The [CPU policy test](../../tests/models/qwen4exp/serve/refill_policy_test.cpp)
passed 32,800 checks. A local harness also exercised the transfer loop
with simulated CUDA and file I/O: 300 normal or low-memory cases, 500
successful direct retries and 600 failures that blocked further use.
It did not induce GPU hardware failures.

## Earlier prototype comparison

Windows x64, RTX 3080 Ti Laptop GPU (16 GiB), 32 GiB RAM, CUDA 13.5,
Qwen4-35B-A3B multilingual v3.2, NVFP4 experts, Q8_0 PLE. The following
measurements compare two **AmperiteK** builds: A is the prior executable
(`e1134893227e…`), B is the instrumented prototype (`893afdee289b…`).
Both enabled MTP copy. Only B enabled `idle_flow`. The integrated source
omits the prototype's timing logs.

```text
basalt --serve --model PACK --gpu 0 --max-context 262144 --max-running 1
  --kv fp16 --ple-io direct --drafter mtp --spec 8 --resident-budget-gib 9.5
  --ram-reserve-mib 2560 --expert-profile data/profiles/qwen4exp-40x256.prof
  --expert-cache 4608 --adapt-swaps 25 --adapt-every 1 --adapt-decay 0.85
  --prefill-cpu-share 0.60 --pool-workers 11 --prompt-cache 6 --grammar on
  --reproducible --prefill 16384 --vram-reserve-mib 768 --checkpoint-pool-mib 379
  --exp mtp_copy=1,idle_flow=1
```

Each trial starts a new engine, loads the model and warms it with the same
short prompt before timing. The review and edit used 26,651 and 27,723
input tokens. The other replay queued four conversations, returned to the
first for a `read` call, then renamed a C++ class. Seconds include prompt
processing. W denotes the mean enforced GPU power limit.

| Workload | Order | Elapsed seconds in order | Limits in order (W) |
| --- | --- | --- | --- |
| Review and edit | ABBA | 29.794, 27.533, 27.621, 29.580 | 156.46, 157.40, 157.99, 156.51 |
| Review and edit | BAAB | 27.631, 29.685, 29.814, 27.867 | 157.94, 157.34, 157.38, 157.19 |
| Four conversations | ABBA | 33.052, 31.114, 31.111, 32.916 | 154.70, 155.75, 155.88, 155.94 |
| Four conversations | BAAB | 31.092, 33.193, 33.093, 31.178 | 154.41, 155.49, 155.85, 155.51 |

| Metric | A → B | Mean limit A / B |
| --- | ---: | ---: |
| Review and edit, mean time to first token | 7.553 → 6.807 s | 156.92 / 157.63 W (requests) |
| Review and edit, elapsed | 29.718 → 27.663 s | 156.92 / 157.63 W |
| Review and edit, decode | 215.91 → 224.57 tok/s | 158.27 / 160.29 W |
| Four conversations, elapsed | 33.064 → 31.124 s | 155.49 / 155.39 W |
| Four conversations, decode | 222.97 → 227.82 tok/s | 156.91 / 156.81 W |

Decode rates divide total generated tokens by total engine decode time:
12,612 tokens in 58.4135 / 56.1616 s for the two long answers, and 1,812
in 8.1265 / 7.9537 s for the four conversations. Review and edit took
23.71 / 22.79 ms per verification window. File-page reclamation overlapped
generation in some runs. The results do not isolate a decode speedup.

The combined engine and server private working set rose by 4.04 and
8.13 MiB on average in the two workloads. Mean device VRAM rose by 3.12
and 1.83 MiB. Peak device VRAM was unchanged or lower. Thermal limits,
clocks and memory differed across runs. In a separate automatic-placement
test with 73K–78K inputs the RAM check kept all six eligible long reads
on direct copies (158.22 / 158.68 W). No gain is claimed for that case.

The four-conversation replay passed 48/48 checks. The review and edit
outputs matched between builds. Both included unwanted Markdown around
the requested first line of the review and a separate numeric answer.
These checks do not establish general quality equivalence. Paired BF16
PPL/KLD, other GPUs and a physical 4 GiB VRAM / 16 GiB RAM system remain
untested.
