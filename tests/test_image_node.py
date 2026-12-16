from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from _comfy_stubs import load_plugin_module


image_node = load_plugin_module("image_node")
sampler_node = load_plugin_module("sampler_node")


class TelaImageTest(unittest.TestCase):
    def test_video_vae_picker_follows_image_vae_and_preserves_legacy_auto(self):
        with patch.object(image_node.folder_paths, "get_filename_list", return_value=["custom/renamed.safetensors"]):
            inputs = image_node.TelaImage.define_schema().inputs
        self.assertEqual([item["id"] for item in inputs[:5]],
                         ["checkpoint", "text_encoder", "image_vae", "video_vae", "prompt"])
        self.assertTrue(inputs[3]["optional"])
        self.assertEqual(inputs[3]["default"], "auto")
        self.assertEqual(inputs[3]["options"], ["auto", "custom/renamed.safetensors"])
        data = {"prompt": {"1": {"class_type": "MieTelaImage",
                                 "inputs": {"video_vae": "custom\\renamed.safetensors"}}}}
        with patch.object(image_node.folder_paths, "get_filename_list", return_value=["custom/renamed.safetensors"]):
            load_plugin_module("nodes").normalize_prompt_model_paths(data)
        self.assertEqual(data["prompt"]["1"]["inputs"]["video_vae"], "custom/renamed.safetensors")

    def test_image_video_encoder_is_only_resolved_for_references(self):
        args = ("image model", "encoder", "image vae", "edit", 512, 512, 0, 1, "euler", "8gb")
        refs = {"ref_image_0": torch.zeros((1, 8, 8, 3))}
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(image_node, "find_executable", return_value=Path("tela")),
              patch.object(image_node, "allocate_comfy_task_directory", return_value=Path(tmp)),
              patch.object(image_node, "prepare_vram_for_subprocess"),
              patch.object(image_node, "load_still", return_value=torch.zeros((1, 8, 8, 3))),
              patch.object(image_node.folder_paths, "get_full_path_or_raise", side_effect=lambda _, f: f) as resolve,
              patch.object(image_node, "run_output_process") as run):
            image_node.TelaImage.execute(*args, reference_images={"ref_image_0": None}, video_vae="unused")
            self.assertNotIn("--video-vae", run.call_args.args[0])
            self.assertEqual(resolve.call_count, 3)
            image_node.TelaImage.execute(*args, reference_images=refs)
            self.assertNotIn("--video-vae", run.call_args.args[0])
            chosen = "custom/renamed.safetensors"
            image_node.TelaImage.execute(*args, reference_images=refs, video_vae=chosen)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--video-vae") + 1], str(Path(chosen).resolve()))
            self.assertEqual(cmd[cmd.index("--image-vae") + 1], str(Path("image vae").resolve()))
            run.side_effect = RuntimeError("video VAE encoder not found: missing.safetensors")
            with self.assertRaisesRegex(RuntimeError, "^video VAE encoder not found: missing.safetensors$"):
                image_node.TelaImage.execute(*args, reference_images=refs, video_vae="auto")

    def test_missing_text_encoder_has_selectable_placeholder(self):
        with patch.object(image_node.folder_paths, "get_filename_list", return_value=[]):
            schema = image_node.TelaImage.define_schema()
        encoder = next(item for item in schema.inputs if item["id"] == "text_encoder")
        self.assertEqual(encoder["options"], [sampler_node.SELECT_ENCODER])
        for selection in (sampler_node.SELECT_ENCODER, "auto", ""):
            with self.assertRaisesRegex(ValueError, "text encoder"):
                image_node.TelaImage.execute("image model", selection, "image vae", "prompt",
                                            1024, 1024, 0, 42, "euler", "auto")

    def test_steps_default_to_auto_and_only_explicit_steps_are_sent(self):
        schema = image_node.TelaImage.define_schema()
        steps = next(item for item in schema.inputs if item["id"] == "steps")
        self.assertEqual((steps["default"], steps["min"]), (0, 0))
        inputs = dict(
            executable=Path("tela"), checkpoint=Path("h3-image"), text_encoder=Path("encoder"),
            image_vae=Path("selected-vae"), prompt_file=Path("prompt.txt"), output=Path("out.png"),
            width=1024, height=1024, seed=42, sampler="euler", vram_budget="auto",
        )
        self.assertNotIn("--steps", image_node.image_command(steps=0, **inputs))
        command = image_node.image_command(steps=6, **inputs)
        self.assertEqual(command[command.index("--steps") + 1], "6")
        self.assertEqual(command[command.index("--image-vae") + 1], "selected-vae")
        self.assertNotIn("--ref", command)
        references = [Path("ref 1.png"), Path("ref 2.png")]
        edit = image_node.image_command(steps=0, reference_images=references, **inputs)
        self.assertEqual(edit[-4:], ["--ref", "ref 1.png", "--ref", "ref 2.png"])
        self.assertNotIn("--steps", edit)

    def test_image_vae_picker_uses_the_full_registered_list_and_requires_selection(self):
        files = ["my renamed weight.safetensors", "subfolder/image-vae.safetensors", "video-vae.safetensors"]
        def available(category):
            return files if category == "vae" else []

        with patch.object(image_node.folder_paths, "get_filename_list", side_effect=available):
            schema = image_node.TelaImage.define_schema()
        vae = next(item for item in schema.inputs if item["id"] == "image_vae")
        self.assertEqual(vae["options"], [sampler_node.SELECT_VAE, *files])
        self.assertEqual(vae["default"], sampler_node.SELECT_VAE)
        for selection in (sampler_node.SELECT_VAE, "auto"):
            with self.subTest(selection=selection), self.assertRaisesRegex(ValueError, "Select a.*Image VAE"):
                image_node.TelaImage.execute("image model", "text encoder", selection, "prompt",
                                            1024, 1024, 0, 42, "euler", "auto")
