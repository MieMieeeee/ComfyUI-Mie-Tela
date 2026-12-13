import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from _comfy_stubs import load_plugin_module


backend = load_plugin_module("backend")
modes = load_plugin_module("lora_modes")
image = load_plugin_module("image_node")
AUTO = backend.LoRA(Path("pika"), 1, "auto")


def dit_header(dtype="I8", prefix=""):
    header = {"token_refiner.blocks.0.attn.qkv_proj.weight": {"dtype": "BF16", "shape": [4, 4]}}
    for i in range(50):
        for name in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
            stem = f"{prefix}blocks.{i}.{name}"
            header[stem + ".weight"] = {"dtype": dtype, "shape": [8, 4]}
            if dtype == "I8":
                header[stem + ".weight_scale"] = {"dtype": "F32", "shape": [8, 1]}
    return header


class LoRAModeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "renamed.safetensors"
        modes._checkpoint_format.cache_clear()

    def write_header(self, header):
        data = json.dumps(header).encode()
        self.path.write_bytes(len(data).to_bytes(8, "little") + data)

    def test_auto_resolves_per_checkpoint_without_mutating_shared_stack(self):
        self.write_header(dit_header())
        stack = (AUTO, backend.LoRA(Path("second"), -.25, "branch"),
                 backend.LoRA(Path("third"), .5, "ref"), backend.LoRA(Path("last"), .8, "auto"))
        with self.assertLogs(modes.logger, level="INFO") as logs:
            self.assertEqual(modes.lora_arguments(self.path, stack),
                             ["pika:1:fold", "second:-0.25:branch", "third:0.5:ref", "last:0.8:fold"])
        self.assertIn("auto -> fold (DiT INT8)", logs.output[0])
        self.assertEqual(modes._checkpoint_format.cache_info().hits, 0)
        self.assertEqual(modes.lora_arguments(self.path.with_name("missing"), stack),
                         ["pika:1:branch", "second:-0.25:branch", "third:0.5:ref", "last:0.8:branch"])
        self.assertEqual(AUTO.mode, "auto")

    def test_explicit_modes_never_probe(self):
        with patch.object(modes, "_auto_mode") as probe:
            self.assertEqual(modes.lora_arguments(self.path, ()), [])
            for mode in ("branch", "fold", "ref"):
                stack = (backend.LoRA(Path("user"), .75, mode),)
                self.assertEqual(modes.lora_arguments(self.path, stack), [f"user:0.75:{mode}"])
            probe.assert_not_called()

    def test_four_bit_probes_take_precedence_over_bf16(self):
        prefix = "model.diffusion_model."
        header = dit_header("BF16", prefix)
        self.assertEqual(modes._dit_format(header), "BF16")
        stem = prefix + "blocks.0.attn.qkv_proj"
        header[stem + ".q_weight"] = {"dtype": "I8"}
        self.assertEqual(modes._dit_format(header), "INT4")
        del header[stem + ".q_weight"]
        header[stem + ".weight"]["dtype"] = "U8"
        header[stem + ".weight_scale"] = {"dtype": "F8_E4M3"}
        header[stem + ".weight_scale_2"] = {"dtype": "F32"}
        self.assertEqual(modes._dit_format(header), "NVFP4")
        self.write_header(header)
        self.assertEqual(modes.lora_arguments(self.path, (AUTO,)), ["pika:1:branch"])

    def test_unknown_mixed_and_invalid_files_are_conservative(self):
        for data in (b"not a valid file", (2**45).to_bytes(8, "little"), b"\x01" + bytes(7) + b"{"):
            self.path.write_bytes(data)
            self.assertEqual(modes.lora_arguments(self.path, (AUTO,)), ["pika:1:branch"])
        header = dit_header()
        header["blocks.49.mlp.fc2.weight"]["dtype"] = "BF16"
        self.write_header(header)
        self.assertEqual(modes.lora_arguments(self.path, (AUTO,)), ["pika:1:branch"])
        del header["blocks.0.attn.out_proj.weight_scale"]
        self.write_header(header)
        self.assertEqual(modes.lora_arguments(self.path, (AUTO,)), ["pika:1:branch"])

    def test_cache_invalidated_by_mtime_or_size(self):
        self.write_header(dit_header())
        for _ in range(2):
            self.assertEqual(modes.lora_arguments(self.path, (AUTO,)), ["pika:1:fold"])
        self.assertEqual(modes._checkpoint_format.cache_info().hits, 1)
        stamp = self.path.stat().st_mtime_ns + 5_000_000_000
        os.utime(self.path, ns=(stamp, stamp))
        modes.lora_arguments(self.path, (AUTO,))
        self.assertEqual(modes._checkpoint_format.cache_info().misses, 2)
        self.write_header({})
        os.utime(self.path, ns=(stamp, stamp))
        self.assertEqual(modes.lora_arguments(self.path, (AUTO,)), ["pika:1:branch"])
        self.assertEqual(modes._checkpoint_format.cache_info().misses, 3)

    def test_image_and_legacy_render_use_the_same_resolver(self):
        self.write_header(dit_header())
        shared = dict(executable="tela", prompt_file="prompt.txt", output="out", width=320, height=192,
                      steps=6, seed=1, sampler="euler", vram_budget="auto", extra_loras=(AUTO,))
        still = image.image_command(**shared, checkpoint=self.path, text_encoder="text", image_vae="vae")
        weights = backend.Weights(self.path, Path("text"), Path("video"), Path("audio"))
        video = backend.render_command(**shared, weights=weights, frames=22, mode="FL2VA",
                                       shift="12/3", lora_strength=1, audio="generate")
        for args in (still, video):
            self.assertIn("pika:1:fold", args)
            self.assertNotIn("pika:1:auto", args)
