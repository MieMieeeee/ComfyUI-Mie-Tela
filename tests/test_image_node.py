from pathlib import Path
import unittest
from unittest.mock import patch

from _comfy_stubs import load_plugin_module


image_node = load_plugin_module("image_node")
sampler_node = load_plugin_module("sampler_node")


class TelaImageTest(unittest.TestCase):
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
