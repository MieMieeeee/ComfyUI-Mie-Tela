"""Per-picture size and prompt-only controls on Tela Ref2VA References V2."""
from io import StringIO
import json
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from _comfy_stubs import load_plugin_module

sampler_node = load_plugin_module("sampler_node")
sampler_v2 = load_plugin_module("sampler_v2")
residency = load_plugin_module("residency")
latent_node = load_plugin_module("latent_node")
latent_worker = load_plugin_module("latent_worker")
install = load_plugin_module("install")

SLOT_IDS = [f"{field}_{n}" for n in range(9) for field in ("size_mode", "megapixels", "prompt_only")]


def picture(width, height):
    return torch.zeros((1, height, width, 3))


class ReferenceSlotSchemaTests(unittest.TestCase):
    def test_v2_appends_nine_fixed_slots_after_the_published_inputs(self):
        legacy = sampler_v2.TelaRef2VAReferences.define_schema().inputs
        current = sampler_v2.TelaRef2VAReferencesV2.define_schema().inputs
        self.assertEqual([port["id"] for port in current[1 + len(legacy):]], ["canvas", "lock_start_s", "lock_end_s", *SLOT_IDS,
                          "additional_reference_videos", "video_megapixels"])
        self.assertFalse(any(port["id"].startswith(("size_mode_", "megapixels_", "prompt_only_")) for port in legacy))
        slots = {port["id"]: port for port in current if port["id"] in SLOT_IDS}
        for n in range(9):
            mode, megapixels, prompt_only = (slots[f"{field}_{n}"] for field in ("size_mode", "megapixels", "prompt_only"))
            self.assertEqual((mode["default"], mode["options"]), ("auto", ["auto", "max", "custom"]))
            self.assertEqual((megapixels["default"], megapixels["min"], megapixels["max"]), (1.0, 0.01, 16.0))
            self.assertIs(prompt_only["default"], False)
            self.assertEqual([port["display_name"] for port in (mode, megapixels, prompt_only)],
                             [f"Picture {n + 1} Size", f"Picture {n + 1} Megapixels", f"Picture {n + 1} Prompt Only"])
            for port in (mode, megapixels, prompt_only):
                self.assertTrue(port["optional"] and port["socketless"], port["id"])

    def test_execute_forwards_only_rows_that_differ_from_the_defaults(self):
        node = sampler_v2.TelaRef2VAReferencesV2
        defaults = {f"{field}_{n}": value for n in range(9)
                    for field, value in (("size_mode", "auto"), ("megapixels", 1.0), ("prompt_only", False))}
        self.assertEqual(node.execute(**defaults).args[0], {"include_guide_audio": False})
        self.assertEqual(node.execute(lock_first_frame="pic", **defaults).args[0],
                         {"include_guide_audio": False, "frame_locks": ("pic", None)})
        changed = dict(defaults, size_mode_0="max", megapixels_0=4.0, size_mode_2="custom", megapixels_2=0.5,
                       prompt_only_2=True, prompt_only_4=True)
        settings = node.execute(**changed).args[0]["picture_settings"]
        self.assertEqual(settings, {
            0: {"size_mode": "max", "megapixels": None, "prompt_only": False},
            2: {"size_mode": "custom", "megapixels": 0.5, "prompt_only": True},
            4: {"size_mode": "auto", "megapixels": None, "prompt_only": True},
        })
        # Megapixels of an auto or max row is ignored, not rejected: the control is hidden in those modes.
        self.assertNotIn(0, node.execute(**dict(defaults, megapixels_0=99.0)).args[0].get("picture_settings", {}))
        for bad, message in (
            (dict(size_mode_2="fit"), "Picture 3 Size must be auto, max or custom"),
            (dict(size_mode_1="custom", megapixels_1=0.0), "Picture 2 Megapixels must be between 0.01 and 16"),
            (dict(size_mode_1="custom", megapixels_1=17), "Picture 2 Megapixels"),
            (dict(size_mode_1="custom", megapixels_1=float("nan")), "Picture 2 Megapixels"),
            (dict(size_mode_1="custom", megapixels_1=True), "Picture 2 Megapixels"),
            (dict(prompt_only_8="yes"), "Picture 9 Prompt Only must be true or false"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                node.execute(**dict(defaults, **bad))


class ReferenceSlotBackendTests(unittest.TestCase):
    def test_max_caps_the_short_edge_at_2048_without_upscaling(self):
        mp = sampler_node.ref_short_edge_megapixels
        self.assertAlmostEqual(mp(4000, 3000), 4000 * (2048 / 3000) * 2048 / (1024 * 1024))
        self.assertAlmostEqual(mp(3000, 4000), mp(4000, 3000))
        self.assertAlmostEqual(mp(1000, 700), 1000 * 700 / (1024 * 1024))
        self.assertAlmostEqual(mp(2048, 2048), 4.0)
        self.assertAlmostEqual(mp(3000, 2048), 3000 * 2048 / (1024 * 1024))

    def test_picture_options_follow_socket_order_and_the_primary_picture_offset(self):
        images = {"ref_image_2": picture(1000, 700), "ref_image_0": picture(4000, 3000), "ref_image_1": None,
                  "ref_image_3": picture(640, 480)}
        settings = {0: {"size_mode": "max", "megapixels": None, "prompt_only": False},
                    1: {"size_mode": "custom", "megapixels": 2.0, "prompt_only": True},
                    2: {"size_mode": "custom", "megapixels": 0.5, "prompt_only": True},
                    3: {"size_mode": "auto", "megapixels": None, "prompt_only": True}}
        pictures = sampler_node.ordered_reference_pictures(images)
        self.assertEqual([p.shape[2] for p in pictures], [4000, 1000, 640])
        megapixels, prompt_refs = sampler_node.reference_picture_options(settings, images, pictures, offset=1)
        self.assertEqual(len(megapixels), 4)
        self.assertEqual(megapixels[0], 0.0)
        self.assertAlmostEqual(megapixels[1], sampler_node.ref_short_edge_megapixels(4000, 3000))
        self.assertEqual(megapixels[2:], [0.5, 0.0])
        # Disconnected socket 1 contributes nothing; indices count Tela's pictures from the primary picture.
        self.assertEqual(prompt_refs, [2, 3])
        self.assertEqual(sampler_node.reference_picture_options({}, images, pictures), ([0.0, 0.0, 0.0], []))
        self.assertEqual(sampler_node.reference_picture_options(settings, None, []), ([], []))

    def test_sample_h3_sends_per_picture_sizes_and_prompt_refs_after_the_anchors(self):
        pictures = [picture(4000, 3000), picture(1000, 700)]
        first, last = picture(64, 64), picture(64, 64)
        settings = {0: {"size_mode": "max", "megapixels": None, "prompt_only": False},
                    1: {"size_mode": "custom", "megapixels": 0.5, "prompt_only": True}}
        common = dict(samples={"samples": torch.zeros((1, 24, 47, 54, 30))}, start_from="empty latent",
                      model_type="Ref2VA", checkpoint="h3", prompt="test", sampler="euler", steps=8, denoise=1.0, seed=1,
                      text_encoder="text", video_vae="video", audio_vae="audio",
                      reference_images={f"ref_image_{i}": p for i, p in enumerate(pictures)})
        with (patch.object(sampler_node, "sampler_outputs"),
              patch.object(sampler_node, "generate_latent", return_value=({}, {}, None)) as generate):
            sampler_node.sample_h3(frame_locks=(first, last), picture_settings=settings, **common)
            kwargs = generate.call_args.kwargs
            self.assertEqual([id(i) for i in generate.call_args.args[8]], [id(i) for i in (*pictures, first, last)])
            self.assertEqual(kwargs["pins"], [None, None, 0, 157])
            self.assertEqual(len(kwargs["picture_megapixels"]), 4)
            self.assertAlmostEqual(kwargs["picture_megapixels"][0], sampler_node.ref_short_edge_megapixels(4000, 3000))
            self.assertEqual(kwargs["picture_megapixels"][1:], [0.5, 0.0, 0.0])
            self.assertEqual(kwargs["prompt_refs"], [1])
            # A primary picture shifts the Autogrow pictures by one in Tela's order.
            sampler_node.sample_h3(reference_image=picture(32, 32), picture_settings={1: {"prompt_only": True}}, **common)
            kwargs = generate.call_args.kwargs
            self.assertEqual((kwargs["picture_megapixels"], kwargs["prompt_refs"]), ([0.0, 0.0, 0.0], [2]))
            # Defaults send what 0.25.0 sent.
            sampler_node.sample_h3(**common)
            kwargs = generate.call_args.kwargs
            self.assertEqual((kwargs["picture_megapixels"], kwargs["prompt_refs"]), ([0.0, 0.0], []))
        # The V2 sampler hands the References V2 output through unchanged.
        references = sampler_v2.TelaRef2VAReferencesV2.execute(size_mode_0="max", prompt_only_1=True).args[0]
        with patch.object(sampler_v2, "sample_h3") as sample:
            sampler_v2.TelaRef2VASamplerV2.execute({}, "hello", "latent", references)
        self.assertEqual(sample.call_args.kwargs["picture_settings"], references["picture_settings"])

    def test_replay_keeps_prompt_only_pictures_out_of_the_references(self):
        blocks = [{"kind": "image", "latent": name} for name in ("primary", "first", "second")] + [{"kind": "video"}]
        settings = {0: {"size_mode": "custom", "megapixels": 0.5, "prompt_only": True}}
        common = dict(samples={"samples": torch.ones((1, 24, 12, 4, 4))}, start_from="input latent", model_type="Ref2VA",
                      checkpoint="h3", prompt="test", sampler="euler", steps=8, denoise=0.5, seed=1, text_encoder="text",
                      video_vae="video", audio_vae="audio", reference_image=picture(32, 32),
                      reference_images={"ref_image_0": picture(64, 64), "ref_image_1": picture(48, 48)})
        with (patch.object(sampler_node, "sampler_outputs"),
              patch.object(sampler_node, "encode_conditions", return_value=([["text", {"minimax_refs": blocks}]], None)) as encode,
              patch.object(sampler_node, "refine_latent", return_value={}) as refine):
            sampler_node.sample_h3(picture_settings=settings, **common)
            # The text encoder still gets all three pictures.
            self.assertEqual(len(encode.call_args.args[5]), 3)
            [(_, meta)] = refine.call_args.args[2]
            self.assertEqual(meta["minimax_refs"], [blocks[0], blocks[2], blocks[3]])
            sampler_node.sample_h3(**common)
            [(_, meta)] = refine.call_args.args[2]
            self.assertEqual(meta["minimax_refs"], blocks)

    def test_generate_latent_gates_prompt_refs_on_the_runtime_and_writes_the_job_keys(self):
        old = install.runtime_features("0.5.19", 5)
        new = install.runtime_features("0.5.20", 5)
        args = ("base", "prompt", (320, 192, 22), 1, "auto", "euler", "1,.5,0", [], [], None, None)
        with patch.object(latent_node, "find_executable", return_value=pathlib.Path(__file__)), \
                patch.object(latent_node, "find_h3_library", side_effect=KeyError("past the gate")):
            with patch.object(latent_node, "executable_features", return_value=old) as features:
                with self.assertRaisesRegex(ValueError, "Tela v0.5.20 or newer"):
                    latent_node.generate_latent(*args, prompt_refs=(0,))
                with self.assertRaises(KeyError):
                    latent_node.generate_latent(*args, picture_megapixels=[0.5])
                features.assert_called_once()
            with patch.object(latent_node, "executable_features", return_value=new), self.assertRaises(KeyError):
                latent_node.generate_latent(*args, prompt_refs=(0,))

        captured = {}

        def resident(_executable, _library, config, output, *_args, **_kwargs):
            captured.update(json.loads(pathlib.Path(config).read_text(encoding="utf-8")))
            np.savez(output, latent=np.zeros((24, 12, 32, 20), dtype=np.float32),
                     audio=np.zeros((3200, 2), dtype=np.float32), audio_rate=np.int64(32000),
                     frames=np.zeros((1, 8, 8, 3), dtype=np.uint8))
            return True

        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            executable = root / "runtime" / "bin" / "tela.exe"
            executable.parent.mkdir(parents=True)
            executable.write_bytes(b"exe")
            library = executable.with_name("h3.dll") if sys.platform == "win32" else executable.parent.parent / "lib" / "libh3.so"
            library.parent.mkdir(exist_ok=True)
            library.write_bytes(b"library")
            tokenizer = root / "runtime" / "assets" / "qwen2-tokenizer"
            tokenizer.mkdir(parents=True)
            (tokenizer / "vocab.json").write_text("{}", encoding="utf-8")
            checkpoint = (root / "models" / "h3.safetensors").resolve()
            images = [picture(8, 8), picture(8, 8), picture(8, 8)]
            with (patch.object(latent_node, "find_executable", return_value=executable),
                  patch.object(latent_node, "executable_features", return_value=new),
                  patch.object(latent_node.folder_paths, "get_temp_directory", return_value=str(root / "temp")),
                  patch.object(latent_node.folder_paths, "get_full_path_or_raise", return_value=str(checkpoint)),
                  patch.object(latent_node, "resolve_weight",
                               side_effect=lambda category, _selection, _default: root / "models" / f"{category}.safetensors"),
                  patch.object(latent_node, "try_resident_task", side_effect=resident)):
                latent_node.generate_latent("h3.safetensors", "prompt", (320, 512, 39), 1, "8gb", "euler", "1,0", [],
                                            images, None, None, picture_megapixels=[0.5, 0.0, 0.0], prompt_refs=(1, 2))
                self.assertEqual(len(captured["references"]), 3)
                self.assertEqual(captured["reference_megapixels"], [0.5, 0.0, 0.0])
                self.assertEqual(captured["prompt_refs"], "s1,s2")
                captured.clear()
                latent_node.generate_latent("h3.safetensors", "prompt", (320, 512, 39), 1, "8gb", "euler", "1,0", [],
                                            images, None, None)
                self.assertNotIn("reference_megapixels", captured)
                self.assertNotIn("prompt_refs", captured)

    def test_worker_emits_prompt_refs_and_fills_picture_megapixels(self):
        job = dict(checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio",
                   tokenizer="tokenizer", vram_budget="auto", sampler="euler", knots="1,0", loras=[])
        default = latent_worker.generation_options(job, 5)
        self.assertEqual(latent_worker.generation_options(dict(job, prompt_refs="s1,s2", pins=[None, None, 0]), 5),
                         [*default, "pins=none,none,0", "prompt-refs=s1,s2"])
        self.assertIn("prompt-refs", residency.PER_RENDER_OPTIONS, "it does not decide what the worker keeps loaded")
        self.assertEqual(latent_worker.generation_options(dict(job, prompt_refs=""), 5), default)

        lib = Mock()
        session = Mock()
        session.load.return_value = lib, 5, latent_worker.InputsV5
        spec = latent_worker.OutputSpec(fps=0, family=b"h3", latent_c=24)
        rgb = np.zeros((32, 64, 3), dtype=np.uint8)
        result = latent_worker.Outputs(frames=rgb.ctypes.data_as(latent_worker.RGB), frame_count=1, width=64, height=32)

        def copy_to(ptr, obj):
            latent_worker.c.memmove(ptr, latent_worker.c.byref(obj), latent_worker.c.sizeof(obj))
            return 0

        lib.h3_get_output_spec.side_effect = lambda engine, ptr: copy_to(ptr, spec)
        lib.h3_render.side_effect = lambda engine, inputs, ptr: copy_to(ptr, result)
        with tempfile.TemporaryDirectory() as d, patch("sys.stderr", new_callable=StringIO):
            folder = pathlib.Path(d)
            references = []
            for index, size in enumerate(((40, 24), (48, 16))):
                path = folder / f"reference-{index + 1}.png"
                Image.new("RGB", size).save(path)
                references.append(str(path))
            output = folder / "image.png"
            job = dict(library="tela.dll", prompt="portrait", seed=42, references=references, width=64, height=32,
                       frames=1, image_options=["image-vae=2d", "audio=none"], vram_budget="8gb",
                       reference_megapixels=[0.5, 0.0])
            latent_worker.render(job, str(output), session)
            inputs = lib.h3_render.call_args.args[1]._obj
            self.assertEqual(inputs.sheet_count, 2)
            self.assertEqual([(inputs.sheets[i].width, inputs.sheets[i].height) for i in range(2)], [(40, 24), (48, 16)])
            self.assertEqual([inputs.sheets[i].megapixels for i in range(2)], [0.5, 0.0])
            del job["reference_megapixels"]
            latent_worker.render(job, str(output), session)
            inputs = lib.h3_render.call_args.args[1]._obj
            self.assertEqual([inputs.sheets[i].megapixels for i in range(2)], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
