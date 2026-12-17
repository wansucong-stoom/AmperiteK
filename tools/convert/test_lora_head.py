"""Compile a miniature PEFT head and check its registration against the actual pack reader."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lora_head import compile_head  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402
from model_sections import q8_0  # noqa: E402
from serve.engine.modelfile import adapter_cache_dir, cache_dir  # noqa: E402
from test_checkpoint import bf16, write_safetensors  # noqa: E402


class HeadTest(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name)
        self.base = self.dir / "original.basalt"
        self.out = self.dir / "compiled.aklora"
        self.config = self.dir / "adapter_config.json"
        self.config.write_text(json.dumps(dict(peft_type="LORA", r=2, lora_alpha=8, target_modules=["lm_head"])))
        rng = np.random.default_rng(17)
        self.w, self.a, self.b = [rng.integers(-20, 21, size=s).astype("<f4") / 16
                                  for s in [(1025, 256), (2, 256), (1025, 2)]]
        write_safetensors(self.dir / "model.safetensors", {
            "lm_head.weight": ("BF16", self.w.shape, bf16(self.w).tobytes())})
        write_safetensors(self.dir / "adapter_model.safetensors", {
            "lm_head.lora_A.weight": ("F16", self.a.shape, self.a.astype("<f2").tobytes()),
            "lm_head.lora_B.weight": ("F32", self.b.shape, self.b.tobytes())})
        self.meta = {"tensors": {"output.weight": {"offset": 0, "shape": [256, 1025], "type": "Q8_0",
                                                  "type_id": 8, "bytes": 1025 * 8 * 34}}}
        self.pack(self.base, self.w)

    def pack(self, path, weights):
        writer = ModelWriter(path)
        writer.add_bytes("gguf", q8_0(weights))
        writer.add_bytes("meta", json.dumps(self.meta).encode())
        writer.close()

    def test_scaled_projection_and_cache_separation(self):
        original = self.base.read_bytes()
        info = compile_head(self.base, self.dir, self.dir, self.out, scale=0.125)
        self.assertEqual(info["factor"], 0.5)
        merged = self.w + (self.b @ self.a) * 0.5
        self.assertEqual(ModelFile(self.out).read("output.weight"), q8_0(merged))
        self.assertEqual(self.base.read_bytes(), original)
        self.pack(self.dir / "merged.basalt", merged)
        base = ModelFile(self.base)
        other = ModelFile(self.dir / "merged.basalt")
        path = adapter_cache_dir(base, self.meta, str(self.out))
        self.assertEqual(len({path, cache_dir(base), cache_dir(other)}), 3)
        with self.assertRaisesRegex(ValueError, "different base"):
            adapter_cache_dir(other, self.meta, str(self.out))
        with self.assertRaises(FileExistsError):
            compile_head(self.base, self.dir, self.dir, self.out)

    def test_zero_scale_and_checksum(self):
        compile_head(self.base, self.dir, self.dir, self.out, scale=0)
        head = ModelFile(self.out)
        self.assertEqual(head.read("output.weight"), q8_0(self.w))
        off, size = head.section("output.weight")
        with self.out.open("r+b") as f:
            f.seek(off + size - 1)
            b = f.read(1)
            f.seek(-1, 1)
            f.write(bytes([b[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, "checksum"):
            adapter_cache_dir(ModelFile(self.base), self.meta, str(self.out))

    def test_wrong_checkpoint_does_not_publish_a_partial_file(self):
        self.w[-1] *= -1
        self.pack(self.base, self.w)
        with self.assertRaisesRegex(ValueError, "differs from base"):
            compile_head(self.base, self.dir, self.dir, self.out)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.dir.glob("*.partial")))

    def test_no_silent_partial_application(self):
        meta = json.loads(self.config.read_bytes())
        meta["target_modules"].append("q_proj")
        self.config.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "only lm_head"):
            compile_head(self.base, self.dir, self.dir, self.out)
        self.assertFalse(self.out.exists())
