# AmperiteK: MTP during long copies

**Experimental, off by default.** The diagnostic `--exp mtp_copy=1` tests
shorter MTP chains during single-slot continuous decoding. We have observed
a different later answer at the same seed, even when the edit itself was
identical. Leave the experiment off for reproducible comparisons.

## Decision and verification

After an eight-row prompt lookup was fully accepted, the scheduler previews
the pending observation on a copy of the policy. It requires all eight
possible neural window lengths to yield to the same full lookup. The suffix
must match at least 24 tokens and have 16 available source tokens without an
end marker. The scheduler also checks context and output room, greedy
sampling, and the absence of active grammar, script and logprob constraints.

The Qwen4 MTP conditional graph still updates the draft state and computes
the first draft. The scheduler's candidate ID occupies the reserved third
word of the existing row record. Both the conditional node and the host
wait stop the chain only on an exact first-token match. The target still
verifies the proposed tokens. There is no change to weight formats, logit
precision, sampling parameters or the target's verification rule.

The first-token test does **not** establish identical future state. An
answer may stop before the next source boundary, leaving no next draft
round to catch up. The exact source of the resulting draft-state difference
has not been isolated.

## Development checks

Windows x64, RTX 3080 Ti Laptop (16 GiB), 32 GiB RAM, CUDA 13.5, Qwen4-35B-A3B
NVFP4 multilingual v3.2. Tests used the local Python service and the engine
protocol. Rates exclude loading, prompt reads and gaps between passes. Watts
are mean enforced limits. The following measurements compare private builds
of the reference and the boundary-aware prototype, not two published releases.

```text
basalt --serve --model PACK --gpu 0 --max-context 262144 --max-running 1
  --kv fp16 --ple-io direct --drafter mtp --spec 8 --resident-budget-gib 11.75
  --ram-reserve-mib 1024 --expert-profile data/profiles/qwen4exp-40x256.prof
  --expert-cache 3264 --adapt-swaps 25 --adapt-every 1 --adapt-decay 0.85
  --prefill-cpu-share 0.60 --pool-workers 11 --prompt-cache 6 --grammar on
  --reproducible --prefill 8192 --vram-reserve-mib 1792 --checkpoint-pool-mib 379
```

The edit replay read a C++ cache through a tool call, renamed its class
and omitted an appendix. All runs reused 103,554 of 104,286 input tokens
and generated the same 439 IDs in 70 windows. The reverse order included
45 seconds of natural cooling after the read, and memory probes between
requests. Do not pool the two series.

| Order (A reference, E experiment) | Decode ms in order | Limits in order (W) | A/E tok/s |
| --- | --- | --- | --- |
| A E E A | 2410.5, 2264.5, 2144.1, 2352.3 | 154.28, 158.42, 160.08, 161.07 | 184.35 / 199.16 |
| E A A E | 2233.4, 2338.6, 2269.9, 2150.7 | 150.17, 151.15, 150.44, 151.45 | 190.52 / 200.27 |

Neither series met all thermal, clock and memory controls. In the reverse
series engine dedicated VRAM averaged and peaked at 12,131.26 MiB in each
edit. A difference of 2,944.93 MiB in resident model-file pages accounted
for most of one pair's RSS gap. Even the pair with matching view returns
showed +1.86 MiB peak combined engine and server RSS. These data do not
establish a general speedup or a zero-memory-cost change.

The two edit series took 34.02/31.49 and 32.92/31.32 ms per window
(29.39/31.76 and 30.38/31.93 windows/s), respectively. An isolated
no-hint check used a single conditional node, `p=0.30`, threshold 0.35,
128 warm-ups and nine batches of 4,096 graph launches. Median time per
launch in A/new/new/A order was 217.78/210.43/217.80/218.95 microseconds
(156.13/156.32/157.20/156.81 W). This measures repeated graph dispatch,
not the kernel in isolation or time saved by skipping later drafts.
The changed CUDA translation unit took 7.82 s summed over `nvcc --time` phases.

## Regression coverage and limitations

- `spec_tests` checks policy eligibility, source boundaries and hint scope.
  `mtp_copy_parity` checks ID and probability publication and conditional
  continuation against the CPU rule. All 900 graph replays passed, with
  76 suppressed continuations. Compute Sanitizer memcheck, initcheck,
  synccheck and racecheck reported no errors (158.13–161.54 W).
- At 104K and 141K, full-file edits and their follow-ups matched the
  reference, including 623,034,880 recorded FP32 logits across both
  conversations. When the 104K edit stopped before an appendix, the
  following numeric answer still matched. A later explanation at
  temperature 0.7, seed 42 first differed in aligned logits at position
  85 and emitted IDs at 87. The final build was checked against both
  recordings of this case: off matched A, on matched E, including the
  different sampled continuation.
- Both implementations passed the read, edit, cache-state, arithmetic and
  three-marker recall tasks at two seeds. Both appended prose to a code-only
  response at one seed. Extracted functions passed 256 cases each. This
  small suite is not evidence of general quality equivalence. No paired
  BF16 PPL or KLD result is available for this pack.
