**English** · [한국어](README.ko.md)

<div align="center">

# AmperiteK

**An [Amperite](https://github.com/Artiik373/amperite) fork for local Qwen4-35B-A3B inference on NVIDIA Ampere GPUs (`sm_86`).**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![Engine v0.2.1](https://img.shields.io/badge/engine-v0.2.1-2563eb?style=flat-square)](CHANGELOG.md)
![CUDA 13](https://img.shields.io/badge/CUDA-13-76b900?style=flat-square&logo=nvidia&logoColor=white)
![Ampere sm_86](https://img.shields.io/badge/Arch-Ampere%20sm__86-76b900?style=flat-square)
![Platforms](https://img.shields.io/badge/OS-Linux%20%7C%20Windows%20x64-475569?style=flat-square)

[Quick start](#quick-start) · [Qwen4 experiments](#qwen4-experiments) · [Models](#models) · [Amperite vs AmperiteK](#amperite-vs-amperitek) · [Development tests](#development-tests) · [Version history](CHANGELOG.md) · [Docs](#documentation)

</div>

---

> [!IMPORTANT]
> **Engine only.** AmperiteK does not host or distribute LLM weights, merged models or LoRA adapters.
> Reuse your existing `.basalt` files or follow the [original Amperite model guide](https://github.com/Artiik373/amperite#models) to obtain or convert a model. Each model and adapter has its own license.

AmperiteK focuses on **decode**: generating the next tokens after the prompt has been read. It optimizes work shared by the CPU and GPU and lets you select a base model, a merged model or a compatible LoRA output head by name. It keeps Amperite's `amperite` build preset, `basalt` executable, version 2 config, web console and OpenAI- and Anthropic-compatible APIs.

> [!NOTE]
> Tested on one Windows laptop with an **NVIDIA GeForce RTX 3080 Ti Laptop GPU (16 GiB, `sm_86`)**. Operation, output equivalence, memory use and speedups are not guaranteed on other configurations. See [what was tested](#development-tests).

**Already using AmperiteK?** The [Qwen4 experiments](#qwen4-experiments) let you try faster expert restoration after long prompts and shorter MTP chains during code edits. Both are off by default. [Latest commits](https://github.com/wansucong-stoom/AmperiteK/commits/main/)

## Amperite vs AmperiteK

**The same 4,507 tokens took 42.08 s to decode on Amperite and 31.07 s on the fastest K build in this comparison.** On 2026-12-17, OpenCode ran Korean writing, Python generation and a C++ file review with Qwen4-35B-A3B on the RTX 3080 Ti Laptop GPU.

| Engine | Decode (tok/s) | vs original | Decode time per run | Mean GPU limit |
| --- | ---: | ---: | ---: | ---: |
| Amperite, based on `b598e89e6` | 107.10 | — | 42.08 s | 158.23 W |
| AmperiteK, revision `32abbd7e4` | 138.94 | +29.73% | 32.44 s | 158.43 W |
| AmperiteK, binary SHA-256 `fd46d60d…` | **145.04** | **+35.42%** | **31.07 s** | 160.11 W |

Each row pools two runs. The outputs and tool arguments matched. Clocks, thermal limits and memory use varied. The [latest engine snapshot](CHANGELOG.md) has not been tested head-to-head against the original in this workload.

[Compare individual tasks](#opencode-cli-long-prompts-and-a-real-file-read) · [RAM and VRAM](docs/precision/amperitek-opencode.md#original-vs-amperitek) · [Other workloads](#development-tests)

## Models

**Already using Amperite?** Keep your model files and `basalt_config.json` where they are. The server resolves relative model paths from the config directory. You can run AmperiteK without copying the weights or converting them again.

**New installation?** Start with [Amperite's model list](https://github.com/Artiik373/amperite#models). The links below go to the original project's instructions. Some models require local conversion. Use the resulting `.basalt` file with this engine.

| Model | Build target | Original Amperite instructions |
| :--- | :--- | :--- |
| Qwen4-35B-A3B | `qwen4exp` | [Pack and conversion](https://github.com/Artiik373/amperite/blob/main/docs/models/qwen4-35b-a3b.md#pack) |
| Qwen3.8-Flash-Next | `qwen4exp` | [Pack](https://github.com/Artiik373/amperite/blob/main/docs/models/qwen38-flash-next.md#pack) |
| Hy4-flash | `hy4flash`, `hy4` | [Pack](https://github.com/Artiik373/amperite/blob/main/docs/models/hy4-flash.md#pack) |
| Inkling 2 Mini | `inkling2` | [Pack](https://github.com/Artiik373/amperite/blob/main/docs/models/inkling2.md#pack) |
| ERNIE-5.5-Flash | `ernie55` | [Pack](https://github.com/Artiik373/amperite/blob/main/docs/models/ernie55.md#pack) |
| GLM-5.3-Flash | `glm5next` | [Pack and conversion](https://github.com/Artiik373/amperite/blob/main/docs/models/glm-5-3-flash.md#pack) |
| GigaChat4-37B-A4B | `gigachat4` | [Work in progress](https://github.com/Artiik373/amperite/blob/main/docs/models/gigachat4.md) |

AmperiteK development checks focus on Qwen4-35B-A3B. See [model support](docs/models/index.md) for other architectures. The optional LoRA feature requires a compatible Q8_0 output head; see the [adapter requirements](docs/configuration/lora-head.md).

## Quick start

| Component | Requirement | Tested configuration |
| --- | --- | --- |
| GPU | NVIDIA compute capability **8.6** (`sm_86`) | **GeForce RTX 3080 Ti Laptop GPU, 16 GiB** |
| CPU | AVX2 | Intel Core i9-12950HX with AVX-VNNI, 32 GiB system RAM |
| Build environment | Linux with GCC 13+ or Windows x64 with VS 2022 | Windows 11 x64, MSVC 14.44 |
| Tools | CUDA 13, CMake 3.25+, Ninja, Python 3.12+ | CUDA 13.5, driver 617.42, CMake 4.4.4, Ninja, Python 3.12.10 |

The [GPU check](include/basalt/cuda_target.hpp) accepts only `8.6`. The RTX 3060 and 3090 also have this capability, but were not tested here. The model, context and expert placement determine how much memory you need. Check your device with:

```sh
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
```

Run the build commands from a terminal on Linux or an [x64 VS 2022 developer terminal](docs/platforms.md#building-on-windows) on Windows. If you already have a working Amperite Python environment, you can reuse it and skip the dependency installation.

```sh
git clone https://github.com/wansucong-stoom/AmperiteK.git
cd AmperiteK
cmake --preset amperite
cmake --build --preset amperite
```

For a new Python environment, run `python -m pip install -r requirements.txt` in the active environment. To build just Qwen4 and Flash-Next, use `cmake --preset amperite -DBASALT_MODELS=qwen4exp` in place of the configure command. See [build options](docs/building.md#building-only-some-models).

### Reuse an Amperite installation

Stop the original server before loading the same model on the same GPU. Replace the example paths with the paths to your existing Python interpreter and config.

**Windows (PowerShell)**

```powershell
.\bin\basalt.exe serve --python "C:\Amperite\.venv\Scripts\python.exe" --config "C:\Amperite\basalt_config.json"
```

**Linux**

```sh
./bin/basalt serve --python "$HOME/amperite/.venv/bin/python" --config "$HOME/amperite/basalt_config.json"
```

### Start with one model

After following the [upstream model instructions](https://github.com/Artiik373/amperite#models), create `basalt_config.json` in the repository root. Replace `models/your-model.basalt` with the path to your own pack.

```json
{
  "version": 2,
  "models": [{ "model": "models/your-model.basalt", "gpu": "0" }],
  "engine": { "expert-cache": "auto" },
  "server": { "port": 8080 }
}
```

Run `./bin/basalt serve --config basalt_config.json` on Linux or `.\bin\basalt.exe serve --config basalt_config.json` on Windows. Open [the web console](http://127.0.0.1:8080/) or use `http://127.0.0.1:8080/v1` as the OpenAI-compatible base URL. An existing config may specify a different port.

### Qwen4 experiments

**Both are off by default.** Existing configs need no changes. Choose the option that matches the work you want to speed up:

| Workload | `engine.exp` | When it applies |
| --- | --- | --- |
| Long prompts or queued conversations | `idle_flow=1` | One GPU, one serving slot. After prefill, the engine can reuse its pinned buffers and readers to restore file-backed experts. With little RAM headroom or a fast direct transfer it keeps copying directly. |
| Edits that reproduce large parts of a file | `mtp_copy=1` | One slot, MTP 8, greedy decoding. A matching first draft can shorten the draft chain. The main model still verifies the proposed tokens. |

To try both, merge these fields into the existing `engine` object in `basalt_config.json`. Keep other settings and put all experiment names in **one** comma-separated `exp` string.

```json
{ "max-running": 1, "drafter": "mtp", "spec": 8, "exp": "mtp_copy=1,idle_flow=1" }
```

Restart the server and check the `exp=` entry in the startup log. It confirms the requested options; each request still has to qualify. To keep only MTP copy, set `"exp": "mtp_copy=1"`. To restore the defaults, remove both names and restart.

**Trade-offs:** `idle_flow` targets the delay before the first token. RAM and VRAM use can rise. With `mtp_copy`, ending an edit before the end of the source can change a later sampled answer even at the same seed. [Expert restore measurements](docs/precision/amperitek-refill.md) · [MTP copy results](#mtp-copy-experiment)

**What changed in practice?** In a four-conversation replay on the RTX 3080 Ti Laptop GPU, switching on `idle_flow` in the [same build](docs/precision/amperitek-refill.md#integrated-build) cut elapsed time from **32.89 to 31.08 s** (−5.52%, 155.10 / 155.44 W). Decode alone changed from 224.69 to 225.78 tok/s (+0.48%, 156.26 / 156.76 W). Mean private working set rose 10.16 MiB and device VRAM rose 1.75 MiB. Clocks and thermal limits varied.

### Optional: switch output heads

For a compatible Qwen4 base, the [converter](docs/configuration/lora-head.md) verifies the checkpoint against the pack, applies a PEFT `lm_head` update in FP32, then writes a complete Q8_0 output matrix to `.aklora`. The base stays read-only. Set `lora-head` on a model entry or use `lora-directory` with an alias to register several heads.

Switching loads a model and rebuilds its draft projections. There is no extra LoRA multiplication per token. This works only for the supported output projection, not arbitrary transformer layers, DoRA or `head_i8` packs. Existing merged models need no adapter.

---

## How it works

Qwen4-35B-A3B selects eight experts per token in each mixture-of-experts layer. Amperite can keep frequently used experts in VRAM and run others on the CPU. With multi-token prediction (MTP), a drafter proposes tokens and the main model verifies a window at a time. The goal is to shorten that window while preserving which proposals are accepted.

| Bottleneck | What changed |
| --- | --- |
| CPU expert computation | The [AVX-VNNI path](src/kernels/cpu/nvfp4_avx2_rows.inc) processes short NVFP4 dot products in pairs, then restores the original order of FP32 additions. |
| Routing and transfers | For short windows the [router](src/models/qwen4exp/kernels/dec_moe_kernels.cuh) groups work within a warp. It sends FP32 rows only for tokens with CPU work. A worker queues eligible GPU-to-RAM copies; slot reuse still waits for completion. |
| CUDA resource pressure | The wide [hyper-connection read](src/models/qwen4exp/kernels/hc_fused.cu) is split into ordered stages using existing scratch space. This reduces register pressure. In contrast, combining normalization, rotary position encoding and cache writes avoids extra launches on eligible FP16 attention paths. |
| Repeated work | [GDN](src/kernels/cuda/gdn_window.cu) shares convolution work across column groups and overlaps independent dot products. A single active MTP slot can reuse one set of verifier graphs. Greedy selection searches vocabulary partitions in parallel and resolves ties by lowest token ID. |

Arithmetic order matters. A trial that reordered two squares passed all 48 random hashes but changed most logits in a verification row. The integrated version preserves rounding explicitly and adds a sensitive regression case. See [kernel checks and timings](docs/precision/amperitek-decode.md).

## Development tests

**2026-12-17, [RTX 3080 Ti Laptop GPU (16 GiB)](#quick-start):** The four suites below compare original Amperite with AmperiteK `32abbd7e4`. Both used the same Qwen4-35B-A3B multilingual v3.2 merge, NVFP4 experts, Q8_0 PLE, FP16 KV, MTP 8, 5,300 GPU expert slots and 11,263 MiB pinned host memory. The fixed placement is for comparison; use automatic placement for normal serving.

These are **development observations**. No suite passed all environmental and memory controls. Rates are total tokens divided by engine decode time, excluding loading, warm-up and prefill. Limits are mean enforced GPU power limits, not power draw.

| Workload | Amperite → AmperiteK (tok/s) | Change | Limit (W) |
| --- | ---: | ---: | ---: |
| Python, TypeScript, C++, English technical writing, SQL | 138.023 → 172.279 | +24.82% | 157.99 → 154.97 |
| Six short prompts including two in Korean | 117.271 → 145.040 | +23.68% | 158.35 → 157.57 |
| Native conversation, structured output, prose | 195.434 → 245.418 | +25.58% | 162.71 → 163.01 |
| Korean fiction and Python, 8,192 tokens each | 133.734 → 168.347 | +25.88% | 164.06 → 163.88 |

- **Output:** Each engine generated 74,462 timed tokens in 25,302 windows. All 55,296 directly captured evaluation IDs matched. A separate replay of the native fixtures matched 9,583 IDs. Matching these inputs does not establish general quality equivalence; paired BF16 PPL/KLD measurements are unavailable.
- **Precision:** The integrated build passed 23 targeted checks. A separate comparison with an intermediate build, rather than stock Amperite, matched 23,093,760 FP32 verifier logits bitwise (154.03 → 160.03 W).
- **Compatibility:** The base, multilingual merge, base with a compiled multilingual head and Uncensored merge passed load, list, status, short chat and unload checks. The merged and compiled multilingual heads matched on 3,072 IDs and 1,276 windows per arm (153.35 → 155.46 W).
- **Limits:** All 54 paired cases showed lower sampled RAM working sets and device VRAM, but private commit sometimes rose. Only two pairs met the GPU clock, memory clock, power limit and temperature thresholds together. Even within a suite, results varied: native prose alone improved 19.49% (163.55 → 164.06 W).
- **Smaller systems:** A separate development build with restricted expert placement reached 26.142 → 27.522 tok/s (+5.28%, 145.54 → 145.42 W) on the same laptop. Mean private working set rose 11.09 MiB. This did not reproduce the OS file cache or physical limits of a machine with 8 GiB VRAM and 16 GiB RAM. Linux, other GPUs, other model families and multi-GPU setups were outside this comparison.

[Test inputs, commands, run-by-run timings and controls](docs/precision/amperitek-ab.md) · [Original Amperite benchmarks](https://github.com/Artiik373/amperite#benchmarks)

### OpenCode CLI: long prompts and a real file read

OpenCode 2.5.1 generated Korean text and Python, continued after an output limit, called `read` and reviewed the file. Long inputs ranged from **103,400 to 106,249 tokens**. With matching expert placement, all ten timed runs produced the same **4,507 token IDs**, 1,496 verification windows and tool arguments per run.

The [three-build comparison](#amperite-vs-amperitek) breaks down as follows. Each engine cell shows **decode tok/s · mean GPU limit in W**. The last column compares `fd46d60d…` with the original.

| Request | Amperite | K `32abbd7e4` | K `fd46d60d…` | vs original |
| --- | ---: | ---: | ---: | ---: |
| Korean guide | 93.17 · 155.19 | 115.10 · 153.74 | 117.78 · 157.24 | +26.41% |
| Python, first response | 114.83 · 157.84 | 150.81 · 158.90 | 156.95 · 160.75 | +36.68% |
| Automatic continuation | 105.95 · 158.31 | 139.67 · 158.41 | 146.42 · 159.13 | +38.20% |
| Generate `read` arguments | 97.06 · 162.36 | 130.71 · 163.64 | 137.07 · 163.93 | +41.22% |
| Review the returned file | 106.98 · 159.52 | 138.14 · 159.73 | 145.51 · 161.17 | +36.02% |

The 107-token `read` row measures generation of the call, not disk speed. Including prompt processing, tool execution and CLI overhead, the full workflow took **79.82 → 67.20 s** (−15.82%, 158.23 → 160.11 W). The review cited the marker in the file. The Python continuation repeated part of a test; generated code was not graded for correctness.

An independent recheck compared **only the two K builds**: `32abbd7e4` → `fd46d60d…` reached 139.327 → 145.722 tok/s (+4.59%, 158.86 → 159.95 W). CLI time fell from 71.26 to 68.69 s.

In the recheck the mean gap from reasoning to the first answer token on long prompts fell from **184.78 to 70.63 ms** (−61.78%). During decode, the engine and server's combined private working set averaged 204 MiB less, while device-wide VRAM averaged 71 MiB more. Separate diagnostics matched engine GPU allocations in all 1,496 windows. Clock and thermal differences also remained. **Neither series establishes a 20% gain at unchanged memory use.**

One separate attempt released 1,792 MiB of experts under RAM pressure and diverged at Python token 66. It was excluded from timing. The cause remains open. The subsequent [mixed-size v8 fix](docs/precision/amperitek-opencode.md#ram-reclamation) prevents a restored swap slot from overlapping its neighbor. The timed NVFP4 model used uniform sizes. The server passed 225 checks, including four with the actual Qwen4 template. [Run order, memory and test limits](docs/precision/amperitek-opencode.md)

### Server replays without the CLI

The [422-turn replay](docs/precision/amperitek-turns.md#replay-method) tested the server with **103,576–104,483 input tokens**, including tool history. A continued reply uses the engine's tokenized text plus the exact generated IDs. Wide attention selection reuses its histogram to track winning blocks. The engine releases host copies of loaded HC8 weights and checks whether a whole KV image could fit before starting speculative allocation.

The drafter now uses the active slot's token history for PLE read-ahead. CPU experts already in RAM need no file hints. In a [six-run comparison](docs/precision/amperitek-slot.md#422-turns-decode-timing-disabled) with 3,264 GPU slots and 12,030 MiB of pinned experts, original Amperite / published AmperiteK (`32abbd7e4`) / development build `910c43f2` reached **92.737 / 118.868 / 119.802 tok/s** (159.78 / 159.75 / 159.42 W). Mean reasoning-to-answer gaps were **296 / 231 / 71 ms**. Generated IDs and tool arguments matched. A separate dump matched the published build bitwise on 529,914,880 FP32 logits (156.63 / 158.30 W).

The observed decode change was +29.18% vs original and +0.79% vs published. The latter pairs disagreed (−3.00%, +4.56%). Peak combined RSS and mean device use exceeded the published build's by 60 and 32 MiB. Neither comparison passed all memory and clock checks.

In a separate [571-turn replay](docs/precision/amperitek-slot.md#571-turns-decode-timing-disabled) at **140,379–141,286 input tokens**, the original, published and `cd2adaeb` builds reached **94.283 / 117.114 / 124.491 tok/s** (161.37 / 161.02 / 161.30 W). All six runs matched on 1,561 generated IDs, 687 windows and tool arguments. Both pairs improved over the published build (+6.18%, +6.42%), but mean device use rose 11 MiB and the memory clock differed by 1.65%. The two replays used different builds and expert placements. Neither establishes a controlled speedup at unchanged memory use.

### MTP copy experiment

On 2026-12-18, the [single-slot experiment](docs/precision/amperitek-copy.md) ran on the RTX 3080 Ti Laptop GPU. Given 104,286 input tokens, Qwen4 renamed a C++ class and omitted an appendix. Every run produced **the same 439 tokens in 70 verification windows**.

| Development comparison | Reference → experiment (tok/s) | Change | Mean power limit (W) |
| --- | ---: | ---: | ---: |
| First series | 184.35 → 199.16 | +8.03% | 157.68 → 159.23 |
| Reverse order | 190.52 → 200.27 | +5.12% | 150.80 → 150.78 |

Tool arguments, the edit and the numeric follow-up matched. In the reverse series, engine dedicated VRAM was 12,131.26 MiB in both builds during the edit. Even with matched model-file page releases, peak combined engine and server RSS rose by 1.86 MiB. Thermal throttling also occurred. These tests establish neither a general chat speedup nor unchanged memory use.

---

## Overlay & Upstream Sync

AmperiteK uses [Amperite's overlay](amperite/README.md) for `sm_86` and also changes shared code under `src/` and `include/`. The tools below track Basalt changes in the original overlay; review AmperiteK's changes separately when merging.

<details>
<summary><strong>How the <code>amperite/</code> overlay works</strong></summary>

| Path | Role |
| :--- | :--- |
| `amperite/overlay.cmake`, `twins.cmake` | Included once from root `CMakeLists.txt`; swaps listed `src/` files for `amperite/sm86/` twins at configure time. |
| `amperite/sm86/` | `sm_86` kernel and host twins mirroring `src/` and `include/`. Originals stay untouched. |
| `amperite/overrides.toml` | Manifest of every twin/patch and the upstream Basalt commit it was reconciled with. |
| `amperite/drift.py`, `sync.sh`, `setup.sh` | Automated upstream drift inspection (`--diff`, `--bump`) and `sync/upstream` merge tooling. |

</details>

<details>
<summary><strong>Syncing with upstream Basalt</strong></summary>

Trigger **Actions → upstream sync → Run workflow** (set repo secret `SYNC_TOKEN` so CI runs on the generated PR), or sync manually:

```sh
amperite/setup.sh                   # once per clone
git merge upstream/main             # resolve conflicts
python3 amperite/drift.py --diff    # inspect upstream changes to overridden files
python3 amperite/drift.py --bump    # record the reconciled upstream commit
```

</details>

---

## Documentation

| Topic | Links |
| :--- | :--- |
| **Run & configure** | [Running](docs/running.md) · [Configuration](docs/configuration/index.md) · [Examples](docs/configuration/examples.md) · [Multi-GPU](docs/configuration/gpus.md) · [Adaptive tier](docs/configuration/adaptive.md) · [Platforms](docs/platforms.md) |
| **Models & packs** | [Model matrix](docs/models/index.md) · [`.basalt` format](docs/model-file.md) · [MS trellis](docs/ms-trellis-qwen4exp.md) · [LoopCD](docs/precision/inkling2-options.md#loopcd) |
| **Quality & port** | [Ampere validation](docs/precision/ampere.md) · [Qwen4-35B-A3B precision](docs/precision/qwen4-35b-a3b.md) · [Methodology](docs/precision/quality.md) |
| **Develop** | [Building](docs/building.md) · [Overlay guide](amperite/README.md) · [Contributing](CONTRIBUTING.md) |

---

## Credits & License

AmperiteK is derived from [Amperite](https://github.com/Artiik373/amperite) and retains its MIT license and third-party notices. [Support the upstream Amperite project](https://github.com/sponsors/artiik373) · [Upstream PayPal](https://www.paypal.com/donate/?hosted_button_id=6JDA4WJHY9Y58).

Built on [Basalt](https://github.com/jesdga95/basalt) (MIT, forked via [Adamant](https://github.com/nixcat-dev/adamant) and [Strata](https://github.com/Niko1221/Strata)), with kernels and methods adapted from [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp), [Infernix](https://github.com/Wallawalla47/Infernix), [NInfer](https://github.com/Neroued/ninfer), [QTIP](https://arxiv.org/abs/2406.11235) / [exllamav3](https://github.com/turboderp-org/exllamav3), [MS (Mad Shift)](https://doi.org/10.5281/zenodo.24145285), and [LoopCD](https://arxiv.org/abs/2610.02185). See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) and [LICENSE](LICENSE) (MIT).
