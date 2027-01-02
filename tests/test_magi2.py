"""MAGI-2 command, file and graph contracts, without a CUDA device."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from _comfy_stubs import load_plugin_module

m = load_plugin_module("magi2_node")


class Magi2Tests(unittest.TestCase):
    def test_clocks_and_presets(self):
        values = dict(resolution="720p", aspect_ratio="9:16", fps="12.5", seconds=2.4,
                      sampler="unipc", steps=16, seed=0, shift=7, audio_shift=3, tier1="default")
        args = m.sampling_args(**values)
        self.assertEqual(args, ["--resolution", "720p", "--aspect-ratio", "9:16", "--fps", "12.5",
                                "--seconds", "2.4", "--sampler", "unipc", "--steps", "16",
                                "--seed", "0", "--shift", "7", "--audio-shift", "3"])
        self.assertEqual(m.sampling_args(**dict(values, tier1="off"))[-2:], ["--tier1", "off"])
        for name, bad in (("fps", "24"), ("steps", True), ("seconds", float("nan")), ("shift", 0),
                          ("sampler", "pika_6"), ("resolution", "1280x720"), ("aspect_ratio", "")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                m.sampling_args(**dict(values, **{name: bad}))

    def test_shard_indices_single_files_and_chinese_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "模型 files"
            root.mkdir()
            (root / "config.json").touch()
            models = dict(checkpoint="model.safetensors.index.json", text_encoder="qwen.gguf",
                          tokenizer="tokenizer.json", audio_latent_stats="audio_latent_stats.safetensors",
                          video_vae="wan.safetensors", turbo_vae="turbo.safetensors", audio_vae="ear.safetensors")
            with patch.object(m.folder_paths, "get_full_path_or_raise", side_effect=lambda _, f: str(root / f)):
                args = m.model_args(models)
                self.assertEqual(args[:4], ["--checkpoint", str(root), "--dit-config", str(root / "config.json")])
                self.assertEqual(args[4:6], ["--text-encoder", str(root / "qwen.gguf")])
                self.assertIn("--audio-latent-stats", args)
                self.assertIn("--turbo-vae", args)
                self.assertNotIn("--video-vae-decode", args)
                with self.assertRaisesRegex(ValueError, "tokenizer"):
                    m.model_args(dict(models, tokenizer=m.SELECT))

    def test_media_and_runtime_requirements(self):
        values = dict(prompt="test", resolution="540p", aspect_ratio="16:9", fps="25", seconds=2,
                      sampler="euler", steps=4, seed=42)
        with self.assertRaisesRegex(ValueError, "Connect Tela MAGI-2"):
            m.TelaMagi2Video.execute({}, **values)
        with patch.object(m, "find_executable"), patch.object(m, "executable_features", return_value=set()):
            with self.assertRaisesRegex(ValueError, "Update Tela"):
                m.TelaMagi2Video.execute({"media": (m.MODELS, {})}, **values)

    def test_runtime_settings_and_prompt_files(self):
        sampler = load_plugin_module("sampler_node")
        # Exercise the real RAM budget validation without requiring an installed runtime.
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(sampler, "find_executable", return_value=Path(__file__)),
              patch.object(sampler, "manual_runtime_identity", return_value=("0.6.4", 5)) as identity):
            args = m.runtime_args({"attention_mode": "dense", "cfg": 3, "negative_prompt": "extra legs",
                                   "ram_budget": "56gb", "refiner_residency": "host"},
                                  work=Path(tmp), magi2=True)
            identity.assert_called_once()
            self.assertEqual(args[args.index("--spark") + 1], "off")
            self.assertEqual(args[args.index("--ram-budget") + 1], "56gb")
            self.assertNotIn("--refiner-residency", args)
            self.assertEqual((Path(tmp) / "negative.txt").read_text(), "extra legs")

    def test_preview_is_opt_in_and_temporary(self):
        for enable in (True, False):
            with (self.subTest(enable=enable), tempfile.TemporaryDirectory() as tmp,
                  patch.object(m, "allocate_comfy_task_directory", return_value=Path(tmp)),
                  patch.object(m, "find_executable"), patch.object(m, "executable_features", return_value={"magi2"}),
                  patch.object(m, "model_args", return_value=[]), patch.object(m, "preview_callback") as preview,
                  patch.object(m, "run_cli") as run, patch.object(m, "video_output") as video):
                options = {"media": (m.MODELS, {}), "live_preview": enable, "vram_budget": "11gb"}
                m.TelaMagi2Video.execute(options, "test", "540p", "16:9", "25", 2, "euler", 4, 42)
                args = run.call_args.args[1]
                self.assertEqual("--preview-out" in args, enable)
                self.assertEqual(preview.called, enable)
                self.assertEqual(run.call_args.kwargs["vram_budget"], "11gb")
                self.assertFalse(list(Path(tmp).glob("inputs-*")))
                video.assert_called_once_with(run.return_value)
