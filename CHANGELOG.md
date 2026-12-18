# AmperiteK version history

`main` is the development branch. Several commits can share an engine version.
When reporting an issue, include both `basalt --version` and the revision of the
source you built (`git rev-parse --short=12 HEAD`). For example, `v0.2.1 + af112e61213a`.

[Latest commits](https://github.com/wansucong-stoom/AmperiteK/commits/main/) ·
[Changes since the last snapshot](https://github.com/wansucong-stoom/AmperiteK/compare/67ce5b76128b8bc6a34e72e42ba3505e7c767215...main) ·
[Upstream history](docs/changelog/index.md)

## v0.2.1 — development snapshots

These links pin the source for each milestone. Build from the linked revision
to reproduce it. The model files and version 2 configuration stay separate.

| Date | Source | What changed |
| --- | --- | --- |
| 2026-12-18 | [67ce5b76128b](https://github.com/wansucong-stoom/AmperiteK/tree/67ce5b76128b8bc6a34e72e42ba3505e7c767215) | Added [conditional expert restoration](docs/precision/amperitek-refill.md) after prefill, with RAM checks and a direct-copy retry. Single GPU and slot, off by default. |
| 2026-12-18 | [d9abf3f82d38](https://github.com/wansucong-stoom/AmperiteK/tree/d9abf3f82d3880e108a0374b2040fbd1c443c80f) | Added a [single-slot MTP copy experiment](docs/precision/amperitek-copy.md) and CPU/CUDA regression tests. Off by default: ending an edit early can change a later sampled answer. |
| 2026-12-17 | [af112e61213a](https://github.com/wansucong-stoom/AmperiteK/tree/af112e61213ad3aaf42d90cccbd0c53d97176262) | The web console counts live throughput only for active slots. Fixed the CUDA build for Q8 output tiles and skipped the inactivity sweep when unconfigured. |
| 2026-12-17 | [e763d7b6c66d](https://github.com/wansucong-stoom/AmperiteK/tree/e763d7b6c66d4c7a04ca246bfe3c21e0adf72086) | Updated tokenization, long-context selection and expert memory recovery. See the [OpenCode tool-call and RAM checks](docs/precision/amperitek-opencode.md). |
| 2026-12-17 | [32abbd7e4325](https://github.com/wansucong-stoom/AmperiteK/tree/32abbd7e4325ad9e817ddceea1570cc966b570fe) | Added [LoRA output heads](docs/configuration/lora-head.md), model selection in the console and [Qwen4 decode optimizations](docs/precision/amperitek-decode.md). |
