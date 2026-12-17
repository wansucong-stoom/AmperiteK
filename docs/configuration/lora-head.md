# AmperiteK: switchable Qwen4 output heads

AmperiteK provides the engine and converter only. Follow [Amperite's Qwen4 pack guide](https://github.com/Artiik373/amperite/blob/main/docs/models/qwen4-35b-a3b.md#pack)
for the model and supply your own compatible PEFT adapter. A pack with an int8 `head_i8` projection cannot use this feature.

Use one original `.basalt` pack with several names in the model picker. Each `.aklora` is a
complete Q8_0 output projection for that pack. The base file is read-only. Existing merged packs
can still be selected directly.

## Compile once

Supply the original pack, the matching checkpoint directory or shard with `lm_head.weight`,
and a PEFT folder with `adapter_config.json` and `adapter_model.safetensors`.

```sh
python tools/convert/lora_head.py --base base.basalt --checkpoint original \
  --adapter my-peft --scale 1 -o adapters/multilingual.aklora
```

Only `lm_head` A/B pairs are supported, with BF16, FP16 or FP32 tensors. Other targets, extra
weights, biases and DoRA are refused. For a different scale, compile to a different file.
The converter verifies the original projection against the pack, writes in blocks and verifies
the result before publishing it. See [precision](../precision/ampere.md#switchable-output-projection).

## Select

```json
{
  "version": 2,
  "models": [
    {"model": "merged.basalt", "alias": "Merged", "variant": "merged"},
    {"model": "base.basalt", "alias": "Base", "lora-directory": "adapters"}
  ]
}
```

`lora-directory` registers the bare model and `Base+multilingual` for `multilingual.aklora`.
Use one directory per base. Restart the server to rescan it. To name just one head, use
`{"model": "base.basalt", "alias": "Custom", "lora-head": "adapters/multilingual.aklora"}`
instead. Paths are relative to the config. These settings belong on the individual model.
`variant` labels an existing pack for the UI (`base` or `merged`); it does not modify weights.

Select a model in the web console or send its exact alias in the API `model` field. Switching
uses the normal model loader, rebuilding the drafter and its cached projections. This incurs a
model load; there is no per-token LoRA pass. Avoid replacing files in place while serving.
The server checks section digests at registration and separates default disk caches by pack
and head. The native `--lora-head FILE` loader checks layout, dimensions and the base header.
