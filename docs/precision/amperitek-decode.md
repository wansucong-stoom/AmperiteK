# AmperiteK: Qwen4 decode checks

These are development checks on one RTX 3080 Ti Laptop GPU, not a performance
guarantee. Power figures are mean enforced GPU limits, not board consumption.
The integrated build, earlier test builds and instrumented recorders are distinct.
See the [A/B record](amperitek-ab.md) for the test inputs, run order, commands,
resource measurements and limits on interpretation.
The [long-conversation checks](amperitek-turns.md) cover the subsequent wide
QSA selection, memory handling and tool-call replay on a separate build.
The [bound-slot checks](amperitek-slot.md) cover PLE read-ahead, CPU file
hints and verifier logits from long conversations and file-backed experts.
The [OpenCode CLI checks](amperitek-opencode.md) cover a real tool call,
separate GPU allocation measurements and RAM reclamation.

## Arithmetic

On a 2048-wide router-free HC read, ordered graph nodes pass sums through the same scratch.
Up to four tokens use adjacent high/residual MMA columns; wider reads pack once per token
in a middle node. Adjacent lanes pack the FP16 high and residual pairs once for all warps.
The three-row down tile overlaps two asynchronous copies with a direct load. A routed
read keeps its work queue.

The normalization sum starts with `fma(x, x, round(y * y))`, then adds the squares
of `z` and `w` by FMA. Exchanging `x` and `y` in this expression passed all 48 random
HC hashes but changed 248,317 of the first 248,320 verification logits (maximum
absolute change 0.206016, 158.59 / 157.77 W). `hc_fused_parity` now repeats a
rounding-sensitive pair, checking normalized values and inline q8_1 against the
routed read and the native quantizer at every width 1–8. The reversed order fails
all eight checks. Explicit round-to-nearest operations restore the hashes and logits.

NVFP4 scale bytes map to half bits then scale by 128; bit 7 is ignored and code 127
maps to zero, checked over all 256 input bytes. The CPU AVX-VNNI path computes
`(weight + 12) · x - 12 sum(x)` in signed 32-bit lanes before scaling. The SIMD
scale conversion moves the exact power of two to the activation scale. Low and high
nibbles accumulate separately; a final lane shuffle restores the original FP32 add
tree. The short dot uses two rows for one token or one row for two tokens. Large
inputs tile tokens to retain the original scratch limit. `nvfp4_cpu_rows_test`
includes 16,384-wide inputs, all window widths and tails.

The router reduces ordered keys and resolves ties by index without changing softmax
or normalization. Single-card split routing with eight choices and up to four tokens
uses warp masks to construct the same ordered groups. A repeated choice in a token
still goes to the CPU. The single-card publisher copies FP32 inputs for tokens
with CPU work and all requested q8_1 inputs for the warm predictor. The local
combine still waits for the pool and accumulates the eight rows in routing order.
Grouping four columns at a time for NVFP4 preserves each column's dot-product tree.
Paired 2048-wide Q8_0 projections stage half rows in two padded shared-memory
buffers; the single 4096-to-2048 projection fixes the tile geometry at compile time.
The wide Q8_0 head screen uses fixed indices for each shuffle stage.
For a plain greedy pick, partitions reduce into unused router scratch and the final
reduction breaks ties by lowest token ID. Sampling, penalties, draft confidence and
ID remapping retain their own paths.

For 16 key and 32 value heads, the short GDN recurrence shares the convolution
across four groups of columns. It pipelines the next key dot with the current
output dot, keeping the original 32-row FMAs and four partial sums. State writes,
head splits, tree windows and segmented windows keep their existing paths.
`dec_gdn_parity --stress-a3b` compares against the instrumented kernel, the CPU
reference and every suffix after committing a prefix, for both output gates.

Resident single-request FP16 attention can use the same fused K normalization,
RoPE and append as the batch prelude. The parallel MTP case requires Q8_0 Q/K/V
projections: the catch-up uses a separate quantized input from the new query.
`qsa_dec_fused_parity 20 1 0 0 1` covers split appends, host mirrors and
multi-axis positions. The single-slot graph cache stores the bound view once.
The pinned eviction worker only submits copies; landing still waits for its
completion event before changing expert placement.

## Why split some kernels and fuse others?

The cost of a kernel boundary depends on what must stay live across it. The old
2,048-wide HC read used about 98 KiB of shared memory per block, allowing at most
one block per SM here. The compiler reported spills of 88 and 220 bytes at window
widths 7 and 8. In the split read the down stage finishes before the up stage
needs its registers. At widths 1–8 the compiled path had no stack, spills or
local load/store instructions. That is a static resource check; achieved
occupancy was not measured. Width 2 also improved despite having no spills before.

Conversely the FP16 attention prelude can normalize, rotate and write the same
key without materializing each intermediate for a new launch. Only eligible
layouts take that path. In the single-slot MTP case, graph capture also skips
the unused home-session copy when the bound view handles every request.

Isolated development measurements, in actual run order. `T` is the window
width. The HC measurements include the new boundaries and rotate 32 weight
sets. GDN is a weighted per-layer time in a 30-layer graph. The last row is a
separate follow-up against the pipelined GDN, not the original kernel.

| Operation | A / B / B / A, µs | Enforced limit, W |
| --- | --- | --- |
| HC read, initial split, T2 | 29.1 / 22.0 / 20.8 / 26.8 | 159.95 / 158.93 / 157.39 / 159.45 |
| HC read, initial split, T8 | 69.3 / 38.4 / 39.3 / 68.6 | 159.95 / 158.93 / 157.39 / 159.45 |
| Route planning, T2 | 3.488 / 1.505 / 1.515 / 3.490 | 159.89–161.48 |
| Greedy reduction, T2 | 61.66 / 10.01 / 11.49 / 61.84 | 157.72 |
| GDN, pipeline | 19.609 / 12.599 / 12.536 / 19.530 | 162.04 / 160.95 (A / B) |
| GDN, static indexing | 12.483 / 12.176 / 12.169 / 12.474 | 159.43 / 159.48 (A / B) |

Graph nodes, copies and CPU work overlap. Adding these differences would
overstate their effect on generation. The end-to-end checks below compare
the combined build, not the contribution of a single change.

## Integrated Release

The Release executable `d8417e9b29b97650…` passed 23 checks, including the 48
frozen HC hashes (161.42 W), the default wide recurrence (161.45 W) and 16 A3B
recurrence hashes with 240 byte-identical shifted suffixes (157.18 W). The wide
test runs two independent 16-row trees and supplies the split path's output
scratch. FP16, INT8, Q4_0 and NVFP4 appends matched the separate kernels in
720 windows per format and split setting (156.15–159.96 W).

The FP16 test also runs the drafter without an indexer, using position stride 16
instead of the two KV heads. Across 32 ring-crossing windows per position mode,
keys, device slots and host mirrors matched bitwise. Maximum absolute error
against CPU double was 6.35e-5 in both modes; maximum relative errors were
0.01656 and 0.01322 (159.45 / 156.23 W).

With 11,263 MiB pinned, 5,300 GPU slots, a 10,240-token prefill cap and the image
encoder omitted on both sides, BTSD and Release matched all 23,093,760 FP32
logits in 93 rows and every selected ID (154.03 / 160.03 W). The dump also has
the same hash as the earlier BTSD run with vision. Two attempts with vision
failed to obtain the planned RAM placement and were excluded before generation.
An instrumented rebuild `39fb128943abc7ae…` matched the previous draft recorder
on all scores and proposal fields: 138,169,278 values on code and English
(144.51 / 147.01 W) and 127,323,392 on Korean, Python and JSON, including
691 extended-vocabulary calls (152.93 / 148.67 W).

Eight interleaved stock/Release text-only runs at the same placement matched
the warm-up, 10,240 evaluation IDs and 3,576 windows per arm on code and English
technical writing (157.99 / 154.97 W). The mean SM clock differed by 3.21%;
this is an identity check, not a power- and clock-matched benchmark.

At that placement the six short prompts matched on all 12,288 evaluation IDs
and 5,720 windows per arm (158.35 / 157.57 W). Merged and interchangeable
heads matched on 3,072 IDs and 1,276 windows each (153.35 / 155.46 W).
The stock benchmark's conversation, structured and prose fixtures matched on
3,882 timed windows per arm (162.71 / 163.01 W), including the logged draft
confidence and cache counts. A separate protocol replay matched 1,153, 7,230
and 1,200 token IDs and the same sequence of 424, 960 and 557 windows per pass.

At a 640 MiB VRAM reserve the integrated build also matched stock on two
8,192-token requests per run (Korean fiction and Python, ABBA, 164.06 / 163.88 W).
All 32,768 evaluation IDs and 12,124 windows per arm matched, including the
hashes of all 128 individual 512-token blocks. The expert cache stayed at
5,300 slots through 72 KV resizes. The mean SM clock differed by 3.66%.

## Development builds

The combined development build `6c3487d0c143354b…` matched the BTSD rebuild on
23,093,760 FP32 verification logits (154.31 / 157.09 W) and 138,169,278 FP32 draft
scores including masks and proposal metadata (144.51 / 147.54 W). In a second
capture including Korean, the short and extended heads ran 1,316 and 691 times.
All 127,323,392 scores and proposal records matched (152.93 / 151.76 W).
At 9,214 MiB pinned and a 1,536-token cap,
stock and the candidate matched all 10,240 code/English IDs and 3,304 windows per
arm (155.51 / 154.77 W) and 12,288 short IDs and 5,668 windows per arm
(157.51 / 157.15 W). At a 640 MiB KV reserve, 32,768 long IDs and 11,964
windows matched (163.98 / 163.63 W). Stock native fixtures matched on 3,664
timed windows per arm (162.62 / 162.48 W); a separate protocol replay matched
all 9,302 IDs, window logs and confidence values per pass.
Merged and adapter heads matched 3,072 IDs and 1,240
windows each (151.73 / 152.63 W). These checks establish identity on the tested
inputs. The short suite included a 708 ms inter-token stall on the stock arm.

## Development identity checks

RTX 3080 Ti Laptop, original `b928b50dede93044…` versus pick1 `5d4829a0384d7eaa…`
or the combined HC/CPU candidate BTSD `68a64ef5e2f97e51…`. Same multilingual v3.2
NVFP4 PLE Q8_0 file, FP16 KV, MTP 8, 5,300 GPU expert slots and 11,263 MiB of host
experts. A 10,240-token prefill cap fixes the internal warm-ups at 10,241 and 5,377
tokens. All evaluation IDs, window counts, acceptance and expert counters matched.
Limits are mean enforced GPU limits.

| Build | Prompts | Order | Tokens per arm | Windows per arm | Limits W |
| --- | --- | --- | ---: | ---: | ---: |
| pick1 | Six short, two Korean | ABBA + BAAB | 12,288 | 5,720 | 159.51 / 160.63 |
| pick1 | Four code, one English explanation | ABBA + BAAB | 10,240 | 3,576 | 159.28 / 159.73 |
| pick1 | Korean fiction and Python, 8,192 each | ABBA | 32,768 | 12,124 | 164.15 / 164.28 |
| BTSD | Six short, two Korean | ABBA | 6,144 | 2,860 | 158.73 / 160.33 |
| BTSD | Four code, one English explanation | ABBA + BAAB | 10,240 | 3,576 | 158.11 / 157.30 |
| BTSD | Korean fiction and Python, 8,192 each | ABBA | 32,768 | 12,124 | 163.94 / 164.17 |
| BTSD | Native conversation, structured, prose | ABBA | 19,166 | 3,882 | 163.29 / 163.25 |

The native runner keeps the stock fixture order and sampling. A separate replay
checked token IDs, draft confidence, window counts and counters (1,153 / 7,230 /
1,200 tokens and 424 / 960 / 557 windows per pass).
Both long requests hit the cap. Physical working sets and device usage were within
64 MiB; private commit and task clocks varied. These are not controlled speed claims.
With automatic prefill the earlier build's warm-ups differed and long IDs diverged
at tokens 32 and 9. Moving experts between processors can change rounding.
With 9,214 MiB pinned and a 1,536-token cap, all 6,144 short IDs also matched for
pick1 (159.04 / 159.33 W).

Separately, 64 Korean tokens matched a pre-kernel diagnostic build `22fd5e6b788ad24a…`
in all 93 verification rows (23,093,760 FP32 logits, zero bit differences).
Automatic prefill: pick1 157.57 / 160.77 W. Fixed prefill: reference 158.59 W;
split2 156.48 W, shortdot 156.44 W, btorder 159.58 W, BTSD 158.75 W and the
source rebuild `69ae8e7c90a92cc8…` 154.31 W.
At 9,214 MiB pinned and a 1,536-token prefill cap the rebuild matched stock
in all 5,120 coding and English tokens and 1,652 windows per arm (ABBA,
155.53 / 157.65 W) and in 32,768 long Korean and Python tokens and 11,964
windows per arm (ABBA, 163.88 / 164.02 W). With 11,263 MiB pinned, the
rebuild's merged and adapter heads matched on 3,072 Korean, Python and JSON
tokens and 1,276 windows per arm (BCCB, 158.68 / 157.61 W).
The 11,263 MiB runs used different routing histories;
only compare IDs within the same placement and prompt order.
No paired BF16 KLD, PPL or top-1 result is available for this head.
