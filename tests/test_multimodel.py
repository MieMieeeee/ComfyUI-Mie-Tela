from fractions import Fraction
from io import BytesIO
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from _comfy_stubs import load_plugin_module

media = load_plugin_module("cli_media")
v2 = load_plugin_module("media_v2")
sampler = load_plugin_module("sampler_v2")
ideogram = load_plugin_module("ideogram_node")
up = load_plugin_module("upscaler")
viggle = load_plugin_module("viggle_node")
backend = load_plugin_module("backend")
from comfy_api.latest import InputImpl


class FamilyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.task = Path(tmp.name)

    def test_v2_splits_existing_inputs_once(self):
        for render in (v2.TelaIdeogramImageV2, v2.TelaH3ImageV2, v2.TelaViggleRemakeV2,
                       v2.TelaImageUpscalerV2, v2.TelaVideoUpscalerV2):
            config = render.config.define_schema()
            self.assertEqual(config.outputs[0]["id"], "options")
            fields = {p.id for p in config.inputs} - {"options", "sigmas"}
            self.assertEqual(fields, render.config.fields)
            inputs = render.define_schema().inputs
            self.assertEqual(inputs[0].id, "options")
            remaining = {p.id for p in inputs[1:]}
            if render is v2.TelaIdeogramImageV2:
                size = next(p for p in inputs if p.id == "size_mode")
                self.assertEqual(size["options"], ["custom", "match first picture"])
                self.assertTrue({"width", "height"} <= remaining)
            expected = {p.id for p in render.source.define_schema().inputs} - {"vram_budget"}
            if render is v2.TelaViggleRemakeV2:
                self.assertTrue(next(p for p in config.inputs if p.id == "sigmas")["optional"])
                expected.add("keyframe_until")
            self.assertFalse(fields & remaining)
            if render is v2.TelaH3ImageV2:
                expected.update(("plato_key", "canvas"))
                self.assertEqual(inputs[-1].id, "canvas")
                self.assertTrue(inputs[-1]["optional"])
                self.assertEqual(config.inputs[-1].id, "plato_key")
                self.assertEqual(config.inputs[-1]["default"], "none")
            self.assertEqual(fields | remaining, expected)

    def test_plato_image_options_are_shared_by_cli_and_preview(self):
        image = load_plugin_module("image_node")
        args = dict(checkpoint="c", text_encoder="te", image_vae="v", steps=0,
                    sampler="lcm", vram_budget="auto")
        self.assertNotIn("plato-key", dict(image.image_options(**args)))
        key = self.task / "中文 path" / "key.safetensors"
        self.assertEqual(dict(image.image_options(**args, plato_key=key))["plato-key"], str(key))
        cmd = image.image_command(**args, plato_key=key, executable="tela", prompt_file="p",
                                  output="o", width=512, height=512, seed=1)
        self.assertEqual(cmd[cmd.index("--plato-key") + 1], str(key))

    def test_h3_canvas_options_match_cli_and_still_worker(self):
        image = load_plugin_module("image_node")
        edit = {"canvas": "source.png", "mask": "mask.png:invert:grow=3:feather=4",
                "denoise": "0.5", "diff-diffusion": "on", "facefix": "on"}
        model = dict(checkpoint="c", text_encoder="te", image_vae="2d", video_vae="3d",
                     steps=0, sampler="lcm", vram_budget="auto", canvas_options=edit.copy())
        cmd = image.image_command(**model, executable="tela", prompt_file="p", output="o",
                                  width=512, height=512, seed=1)
        job = image.still_job("dll", "tok", {}, [], "prompt", 512, 512, 1, model, progress_file="progress")
        for key, value in {**edit, "image-vae": "2d", "video-vae": "3d"}.items():
            self.assertIn(f"{key}={value}", job["image_options"])
            pos = cmd.index("--" + key)
            self.assertEqual(cmd[pos+1], "-o" if key == "facefix" else value)
        self.assertEqual(model["canvas_options"], edit)
        self.assertEqual(job["references"], [])
        self.assertNotIn("--ref", cmd)
        model.pop("canvas_options")
        plain = image.image_command(**model, executable="tela", prompt_file="p", output="o",
                                    width=512, height=512, seed=1)
        for flag in ("--canvas", "--mask", "--facefix", "--video-vae"):
            self.assertNotIn(flag, plain)

    def test_runtime_before_or_after_ideogram_reaches_cli(self):
        weights = dict(checkpoint="c", text_encoder="te", vae="v", snapback="off")
        runtime = dict(vram_budget="auto", custom_vram_budget="12160MiB", gpu_limit="75%", preload_codecs="off")
        pack = v2.TelaIdeogramOptions.execute
        config = sampler.TelaRuntimeSettings.execute
        first = config(**runtime).args[0]
        a = pack(options=first, **weights).args[0]
        b = config(options=pack(**weights).args[0], **runtime).args[0]
        self.assertEqual(a, b)
        self.assertNotIn("media", first)
        with (patch.object(ideogram, "run_cli") as run,
              patch.object(ideogram, "load_still", return_value=torch.zeros((1, 2, 2, 3))),
              patch.object(ideogram, "allocate_comfy_task_directory", return_value=self.task)):
            run.return_value = self.task / "test.png"
            v2.TelaIdeogramImageV2.execute(b, prompt="ABC", size_mode="custom", width=512, height=512,
                                         seed=42, steps=12)
            args = run.call_args.args[1]
            for flag, value in [("--vram-budget", "12160mb"), ("--gpu-limit", "75"),
                                ("--preload-codecs", "off"), ("--snapback", "off")]:
                self.assertEqual(args.count(flag), 1)
                self.assertEqual(args[args.index(flag) + 1], value)
        with self.assertRaisesRegex(ValueError, "Tela Upscaler Options"):
            v2.TelaVideoUpscalerV2.execute(a, video=None)

    def test_options_are_reusable_for_both_upscalers(self):
        runtime = {"gpu_limit": 80, "vram_budget": "12gb"}
        opts = v2.TelaUpscalerOptions.execute(options=runtime, upscaler="main", decoder="vae", scale="2",
                                             family={"family":"RelayVSR", "detail":0, "batch":5}).args[0]
        with (patch.object(up, "resolve_upscaler", side_effect=lambda x,*args: x),
              patch.object(up, "run_cli", return_value=self.task / "test.png") as call,
              patch.object(up, "load_still", return_value=torch.zeros((1,2,2,3))),
              patch.object(up, "upright_video_source", return_value="src.mp4"),
              patch.object(up, "video_output"),
              patch.object(up, "allocate_comfy_task_directory", return_value=self.task)):
            v2.TelaVideoUpscalerV2.execute(opts, video=None)
            v2.TelaImageUpscalerV2.execute(opts, images=torch.zeros((1,3,3,3)))
            self.assertEqual(call.call_count, 2)
            for invocation in call.call_args_list:
                self.assertEqual(invocation.args[1][2:], ["--upscaler", "main:x2:vae=vae:detail=0",
                                                         "--gpu-limit", "80", "--vram-budget", "12gb"])

    def test_cli_guidance_and_windows(self):
        opts = sampler.TelaGuidanceSettings.execute(cfg=3.0, negative_prompt="字幕", guidance="zero-star").args[0]
        opts = sampler.TelaWindowSettings.execute(options=opts, force_single_pass=True).args[0]
        args = media.runtime_args(opts, h3=True, work=self.task, frames=124)
        self.assertEqual(args[args.index("--window-frames")+1], "124")
        self.assertEqual(args[args.index("--cfg")+1], "3.0")
        self.assertEqual(args[args.index("--guidance")+1], "zero-star")
        self.assertEqual((self.task.parent / args[args.index("--prompt-neg")+1][1:]).read_text(encoding="utf8"), "字幕")
        with self.assertRaisesRegex(ValueError, "Guidance"):
            media.runtime_args(opts)
        with self.assertRaisesRegex(ValueError, "Frames"):
            media.runtime_args(opts, h3=True, work=self.task, frames=0)

    def test_ideogram_cli_with_ordered_batch_and_lora_stack(self):
        observed = []
        def capture(command, output, *_args, **kwargs):
            self.assertEqual(kwargs["cwd"], self.task)
            prompt = self.task / command[command.index("--prompt")+1][1:]
            self.assertEqual(prompt.read_text(encoding="utf8"), "海报")
            refs = [Path(command[i+1]) for i, flag in enumerate(command) if flag == "--ref"]
            for path in refs:
                with Image.open(path) as im:
                    observed.append(im.getpixel((0, 0))[0])
            self.assertFalse(set(command) & {"--image-vae", "--video-vae", "--audio", "--audio-vae",
                                            "--steps", "--size", "--cfg", "--sampler"})
            self.assertEqual(command[command.index("--snapback")+1], "on")
            self.assertEqual(command[command.index("--vae")+1], str(self.task / "vae"))
            self.assertEqual([command[i+1] for i,k in enumerate(command) if k == "--lora"],
                             ["a:1:fold", "b:-2:branch", "c:0.5"])
            Image.new("RGB", (8, 4), "white").save(output)

        with (patch.object(ideogram, "allocate_comfy_task_directory", return_value=self.task),
              patch.object(ideogram, "weight_path", side_effect=lambda k,v: self.task / v),
              patch.object(media, "find_executable", return_value=self.task / "tela"),
              patch.object(media, "prepare_vram_for_subprocess"),
              patch.object(media, "run_output_process", side_effect=capture)):
            result = ideogram.TelaIdeogramImage.execute(
                "main", "clip", "vae", "海报", "match first picture", 100, 200, 0, 4, "auto", "on",
                {"ref_image_10": torch.ones(1, 3, 3, 3), "ref_image_3": None,
                 "ref_image_2": torch.stack([torch.zeros(2, 2, 3), torch.full((2, 2, 3), .5)])},
                [backend.LoRA("a", 1, "fold"), backend.LoRA("b", -2), backend.LoRA("c", .5, "auto")])
        self.assertEqual(observed, [0, 127, 255])
        self.assertEqual(tuple(result.args[0].shape), (1, 4, 8, 3))
        self.assertEqual(list(self.task.iterdir()), [])

    def test_custom_size_and_snapback_omission(self):
        args = ideogram.ideogram_args("c", "t", "v", "@p", "custom", 640, 480, 12, 0, "", "default", [], [])
        self.assertIn("640x480", args)
        self.assertIn("12", args)
        self.assertNotIn("--snapback", args)
        with self.assertRaisesRegex(ValueError, "reference"):
            ideogram.ideogram_args("c", "t", "v", "@p", "match first picture", 1, 1, 0, 0, "", "off", [], [])

    def test_ideogram_size_is_validated_before_render(self):
        for width, height in [(0, 512), (512, 16385), (True, 512), (512, 1.5), ("512", 512)]:
            with self.subTest(width=width, height=height), self.assertRaisesRegex(ValueError, "16384"):
                ideogram.ideogram_args("c", "t", "v", "@p", "custom", width, height, 12, 0, "", "off", [], [])
        ideogram.validate_size("custom", 1, 16384)
        ideogram.validate_size("match first picture", None, None)
        with self.assertRaisesRegex(ValueError, "Size Mode"):
            ideogram.ideogram_args("c", "t", "v", "@p", "other", 512, 512, 0, 0, "", "off", ["p"], [])
        with patch.object(ideogram, "allocate_comfy_task_directory") as allocate:
            with self.assertRaisesRegex(ValueError, "width"):
                v2.TelaIdeogramImageV2.execute(v2.TelaIdeogramOptions.execute(
                    checkpoint="c", text_encoder="t", vae="v", snapback="off").args[0],
                    prompt="edit", size_mode="custom", width=0, height=512, steps=12, seed=0)
            allocate.assert_not_called()

    def test_ideogram_size_boxes_offer_multiples_of_16(self):
        for cls in (ideogram.TelaIdeogramImage, v2.TelaIdeogramImageV2):
            fields = {item.id: item for item in cls.define_schema().inputs}
            for name in ("width", "height"):
                self.assertEqual([fields[name][key] % 16 for key in ("min", "step", "default")], [0, 0, 0])
                self.assertLessEqual(fields[name]["min"], 1)  # "Match first picture" ignores the size, saved prompts can hold 1.

    def test_family_round_trip_and_windows_spec(self):
        opts = {"family": "RelayVSR", "interval": "15", "detail": 0, "batch": 0, "overlap": "0",
                "color_fix": "off", "noise": 0, "tile": "0", "tile_overlap": "0"}
        def build():
            return up.upscale_spec("D:/超分 模型/m", "E:/a b/vae", opts, "2", "bf16", "0")
        prefix = "D:/超分 模型/m:x2:vae=E:/a b/vae:quant=bf16:seed=0:"
        self.assertEqual(build(), prefix + "detail=0:interval=15")
        opts["family"] = "SeedVR2"
        self.assertEqual(build(), prefix + "color-fix=off:batch=0:overlap=0:tile=0:tile-overlap=0:noise=0")
        opts["family"] = "RelayVSR"
        self.assertEqual(build(), prefix + "detail=0:interval=15")
        self.assertEqual(up.upscale_spec("m", None, dict(family="SeedVR2", color_fix="default")), "m")
        with self.assertRaises(ValueError):
            up.upscale_spec("m", None, dict(family="RelayVSR", detail="1:batch=0"))
        with patch.object(up, "run_cli") as run:
            up._upscale(self.task, "clip.mp4", build(), "x.mp4")
            run.assert_called_once_with(self.task, ["-i", "clip.mp4", "--upscaler", build()], "x.mp4")

    def test_model_roots_and_unregistered_seed_folder(self):
        folder = self.task / "SEEDVR2"
        folder.mkdir()
        (folder / "a.pt").touch()
        with (patch.object(up.folder_paths, "get_filename_list", return_value=["a.pt"]),
              patch.object(up.folder_paths, "get_folder_paths", return_value=[str(self.task / "diffusion_models")]),
              patch.object(up.folder_paths, "supported_pt_extensions", {".pt"}, create=True)):
            self.assertEqual(set(up.model_files()), {"diffusion_models/a.pt", "upscale_models/a.pt", "SEEDVR2/a.pt"})
            self.assertEqual(up.resolve_upscaler("SEEDVR2/a.pt"), folder.resolve() / "a.pt")
            self.assertIsNone(up.resolve_upscaler(up.AUTO, True))
            with self.assertRaises(ValueError):
                up.resolve_upscaler("SEEDVR2/../a.pt")

    def test_video_file_memory_and_trim(self):
        original = self.task / "original.mov"
        original.write_bytes(b"source")
        class File:
            def get_active_trim_window(self): return (0, 0)
            def get_active_crop_rect(self): return None
            def get_stream_source(self): return original
            def get_components(self): return "edited"
        with patch.object(InputImpl, "VideoFromFile", File):
            video = File()
            self.assertEqual(media.video_source(video, self.task), original.resolve())
            video.get_stream_source = lambda: BytesIO(b"memory")
            self.assertEqual(media.video_source(video, self.task).read_bytes(), b"memory")
            with patch.object(media, "_components_to_file") as export:
                video.get_active_crop_rect = lambda: (0, 0, 10, 10)
                media.video_source(video, self.task)
                video.get_active_crop_rect = lambda: None
                video.get_active_trim_window = lambda: (0, 2)
                media.video_source(video, self.task)
                self.assertEqual(export.call_count, 2)
                export.assert_called_with("edited", self.task / "source.mkv")

    def test_component_video_lossless(self):
        try:
            import av
        except ImportError:
            self.skipTest("Requires PyAV")
        frames = torch.stack([torch.zeros(16, 32, 3), torch.ones(16, 32, 3)])
        for sound in (None, *(dict(waveform=torch.rand(1, n, 3200), sample_rate=48000) for n in (1, 2, 6))):
            data = SimpleNamespace(images=frames, frame_rate=Fraction(30000, 1001), audio=sound)
            path = self.task / "sample.mkv"
            media._components_to_file(data, path)
            with av.open(str(path)) as clip:
                self.assertEqual(len(clip.streams.audio), int(sound is not None))
                self.assertEqual(clip.streams.video[0].average_rate, data.frame_rate)
                self.assertEqual([int(f.to_ndarray(format="rgb24").mean()) for f in clip.decode(video=0)], [0,255])
            if sound:
                with av.open(str(path)) as clip:
                    pcm = torch.cat([torch.from_numpy(frame.to_ndarray()) for frame in clip.decode(audio=0)], dim=-1)
                    # The samples of all channels are interleaved.
                    self.assertTrue(torch.equal(pcm.reshape(3200, -1).T, sound["waveform"][0]))
        data.audio = dict(waveform=torch.zeros(1, 2, 0), sample_rate=48000)
        media._components_to_file(data, path)
        with av.open(str(path)) as clip:
            self.assertFalse(clip.streams.audio)

    def test_viggle_size_widgets(self):
        for cls in (viggle.TelaViggleRemake, v2.TelaViggleRemakeV2):
            fields = {item.id: item for item in cls.define_schema().inputs}
            self.assertIn("size", fields)
            self.assertEqual(fields["size_mode"]["options"], ["Megapixels", "Match Source", "Custom", "Tela Default"])
            self.assertEqual(fields["megapixels"]["default"], 0.5)
            self.assertEqual([fields[k]["step"] for k in ("width", "height")], [32, 32])

    def test_viggle_size_reaches_tela(self):
        for task in ("swap", "edit"):
            options = v2.TelaViggleOptions.execute(checkpoint="c", text_encoder="te", video_vae="v",
                                                   audio_vae="a", task_type=task, pins="", knots="").args[0]
            for mode, expected in [("Megapixels", "0.5mp"), ("Match Source", "1088x1920"),
                                   ("Custom", "960x544"), ("Tela Default", None), (None, "320x192"),
                                   ("Match Source", "320x192")]:
                with (self.subTest(task=task, mode=mode, expected=expected),
                      patch.object(viggle, "allocate_comfy_task_directory", return_value=self.task),
                      patch.object(viggle, "upright_video_source", return_value="source.mp4"),
                      patch.object(InputImpl, "VideoFromFile",
                                   return_value=SimpleNamespace(get_dimensions=lambda: (1080, 1920))),
                      patch.object(viggle, "video_output"), patch.object(viggle, "run_cli") as run):
                    # A client may leave inactive fields in the request after changing mode.
                    size = dict(size_mode=mode, megapixels=.5, width=960, height=544) if mode else {}
                    if expected == "320x192":  # A wired size counts, whatever the mode says.
                        size["size"] = expected
                    v2.TelaViggleRemakeV2.execute(options, video=None, **size, frames=22,
                                                 prompt="edit", seed=42)
                    args = run.call_args.args[1]
                    if expected is None:
                        self.assertNotIn("--size", args)
                        continue
                    self.assertEqual(args.count("--size"), 1)
                    self.assertEqual(args[args.index("--size") + 1], expected)
                    self.assertEqual(args[args.index("--frames") + 1], "22")

    def test_viggle_size_validation(self):
        for dims, expected in [((1920, 1080), "1920x1088"), ((544, 960), "544x960"), ((12, 48), "32x64")]:
            video = SimpleNamespace(get_dimensions=lambda: dims)
            self.assertEqual(viggle.viggle_size(video, {"size_mode": "Match Source"}), expected)
        for invalid in [dict(size_mode="invalid"), dict(size_mode="Custom", width=960, height=540),
                        dict(size_mode="Megapixels", megapixels=0), dict(size_mode="Megapixels", megapixels=float("nan"))]:
            with self.assertRaises(ValueError):
                viggle.viggle_size(None, invalid)

    def test_viggle_video_first_and_explicit_knots(self):
        for mode, knots, expected in [("swap", "", None), ("edit", "", viggle.EDIT_KNOTS), ("edit", "1,0", "1,0")]:
            args = viggle.viggle_args("model", "clip", "vae", "audio", mode, "video", ["a","b"],
                                      "@text", "", 0, 0, "none,0", knots, "auto")
            self.assertEqual([args[i+1] for i,k in enumerate(args) if k == "--ref"], ["video", "a", "b"])
            self.assertNotIn("--frames", args)
            self.assertEqual(args[args.index("--pins")+1], "none,0")
            self.assertEqual(args[args.index("--knots")+1] if "--knots" in args else None, expected)

    def test_viggle_guide_megapixels_change_only_their_own_flag(self):
        shared = ("model", "clip", "vae", "audio", "swap", "video", ["a"], "@text", "0.5mp", 22, 42, "", "", "auto")
        # The command of 0.26.0.
        plain = ["--preset", "viggle-remake", "--checkpoint", "model", "--text-encoder", "clip",
                 "--video-vae", "vae", "--video-vae-decode", "vae", "--audio-vae", "audio",
                 "--ref", "video", "--ref", "a", "--prompt", "@text", "--seed", "42",
                 "--frames", "22", "--size", "0.5mp", "--vram-budget", "auto"]
        self.assertEqual(viggle.viggle_args(*shared), plain)
        self.assertEqual(viggle.viggle_args(*shared, 0), plain)
        for value, text in ((0.28, "0.28"), (1, "1"), (-1, "-1")):  # Tela checks the range.
            args = viggle.viggle_args(*shared, value)
            at = args.index("--guide-megapixels")
            self.assertEqual(args[at + 1], text)
            self.assertEqual(args[:at] + args[at + 2:], plain)

    def test_viggle_guide_megapixels_from_both_nodes(self):
        size = ["reference_images", "size_mode", "megapixels", "width", "height"]
        for cls, published in (
            (viggle.TelaViggleRemake, ["video", "checkpoint", "text_encoder", "video_vae", "audio_vae", "task_type", "prompt",
                                       "size", "frames", "seed", "pins", "knots", "vram_budget", *size]),
            (v2.TelaViggleRemakeV2, ["options", "video", "prompt", "size", "frames", "seed", *size]),
        ):
            # Saved workflows list widget values by position, so a new control goes last.
            *old, control = cls.define_schema().inputs
            self.assertEqual([item.id for item in old], published)
            self.assertEqual(control.id, "guide_megapixels")
            self.assertEqual([control[key] for key in ("default", "optional", "socketless", "advanced")], [0, True, True, True])
        weights = dict(checkpoint="c", text_encoder="te", video_vae="v", audio_vae="a", task_type="swap", pins="", knots="")
        options = v2.TelaViggleOptions.execute(**weights).args[0]
        render = dict(video=None, size_mode="Tela Default", frames=0, prompt="swap", seed=42)
        for name, run_node in (("V1", lambda **new: viggle.TelaViggleRemake.execute(**weights, **render, vram_budget="auto", **new)),
                               ("V2", lambda **new: v2.TelaViggleRemakeV2.execute(options, **render, **new))):
            for new, sent in (({}, []), ({"guide_megapixels": 0}, []), ({"guide_megapixels": 0.28}, ["0.28"])):
                with (self.subTest(node=name, new=new),
                      patch.object(viggle, "allocate_comfy_task_directory", return_value=self.task),
                      patch.object(viggle, "upright_video_source", return_value="source.mp4"),
                      patch.object(viggle, "video_output"), patch.object(viggle, "run_cli") as run):
                    run_node(**new)
                    args = run.call_args.args[1]
                    self.assertEqual([args[i + 1] for i, flag in enumerate(args) if flag == "--guide-megapixels"], sent)

    def test_viggle_keyframe_until_reaches_tela_only_when_changed(self):
        # Saved workflows list widget values by position, so the new control goes last.
        *old, control = v2.TelaViggleOptions.define_schema().inputs
        self.assertEqual([item.id for item in old], ["checkpoint", "text_encoder", "video_vae", "audio_vae", "task_type",
                                                     "pins", "knots", "options", "sigmas"])
        self.assertEqual(control.id, "keyframe_until")
        self.assertEqual([control[key] for key in ("default", "optional", "socketless", "advanced")], [0.9, True, True, True])
        weights = dict(checkpoint="c", text_encoder="te", video_vae="v", audio_vae="a", task_type="swap", pins="", knots="")
        commands = []
        for new, sent in (({}, []), ({"keyframe_until": 0.9}, []), ({"keyframe_until": 0.0}, ["0"]),
                          ({"keyframe_until": 0.5}, ["0.5"])):
            options = v2.TelaViggleOptions.execute(**weights, **new).args[0]
            with (self.subTest(new), patch.object(viggle, "allocate_comfy_task_directory", return_value=self.task),
                  patch.object(viggle, "upright_video_source", return_value="source.mp4"),
                  patch.object(viggle, "write_prompt", return_value="@prompt"),
                  patch.object(viggle, "video_output"), patch.object(viggle, "run_cli") as run):
                v2.TelaViggleRemakeV2.execute(options, video=None, size_mode="Tela Default", frames=0, prompt="swap", seed=42)
                args = run.call_args.args[1]
                self.assertEqual([args[i + 1] for i, flag in enumerate(args) if flag == "--keyframe-until"], sent)
                commands.append(args)
        self.assertEqual(commands[0], commands[1])
        self.assertEqual(len(commands[2]), len(commands[0]) + 2)

    def test_cli_render_nodes_forward_the_vram_handoff(self):
        refvsr = load_plugin_module("refvsr_node")
        budget = {"vram_budget": "Custom", "amount": 7230, "unit": "MB"}
        devices = patch.object(load_plugin_module("gpu_device"), "visible_cuda_count", return_value=2)
        devices.start()
        self.addCleanup(devices.stop)
        chained = dict(vram_budget="7230mb", keep_comfy_models=True, device=torch.device("cuda:1"))
        bare = dict(vram_budget="auto", keep_comfy_models=False)
        ideogram_options = v2.TelaIdeogramOptions.execute(checkpoint="c", text_encoder="te", vae="v", snapback="off").args[0]
        viggle_options = v2.TelaViggleOptions.execute(checkpoint="c", text_encoder="te", video_vae="v", audio_vae="a",
                                                      task_type="swap", pins="", knots="").args[0]
        upscaler_options = v2.TelaUpscalerOptions.execute(upscaler="main", decoder="vae", scale="2",
                                                          family={"family": "RelayVSR", "detail": 0, "batch": 5}).args[0]
        refvsr_options = refvsr.TelaRefVSRSettings.execute("taomate.safetensors").args[0]
        model = dict(checkpoint="c", text_encoder="te", video_vae="v", audio_vae="a")
        video = SimpleNamespace(get_dimensions=lambda: (1080, 1920))
        calls = [
            (ideogram, lambda o: v2.TelaIdeogramImageV2.execute(o, prompt="ABC", size_mode="custom", width=512, height=512,
                                                                seed=42, steps=12), ideogram_options),
            (viggle, lambda o: v2.TelaViggleRemakeV2.execute(o, video=video, size_mode="Tela Default", frames=22,
                                                             prompt="edit", seed=42), viggle_options),
            (up, lambda o: v2.TelaImageUpscalerV2.execute(o, images=torch.zeros((1, 3, 3, 3))), upscaler_options),
            (up, lambda o: v2.TelaVideoUpscalerV2.execute(o, video=None), upscaler_options),
            (refvsr, lambda o: refvsr.TelaRefVSRVideo.execute(model, o, video=None, prompt="x", seed=1), refvsr_options),
        ]
        for module, render, options in calls:
            for settings, expected in ((sampler.TelaRuntimeSettingsV2.execute(options=options, vram_budget=budget,
                                                                              keep_comfy_models=True,
                                                                              gpu_device="cuda:1").args[0], chained),
                                       (options, bare)):
                with (self.subTest(node=render.__code__.co_firstlineno, expected=expected),
                      patch.object(module, "run_cli", return_value=self.task / "test.png") as run,
                      patch.object(module, "allocate_comfy_task_directory", return_value=self.task),
                      patch.object(module, "load_still", return_value=torch.zeros((1, 2, 2, 3)), create=True),
                      patch.object(module, "resolve_upscaler", side_effect=lambda x, *args: x, create=True),
                      patch.object(module, "upright_video_source", return_value="source.mp4", create=True),
                      patch.object(module, "video_output", create=True)):
                    render(settings)
                    run.assert_called_once()
                    self.assertEqual(run.call_args.kwargs, expected)
                    if run.call_args.args[1] and "--vram-budget" in run.call_args.args[1]:
                        args = run.call_args.args[1]
                        self.assertEqual(args[args.index("--vram-budget") + 1], expected["vram_budget"])

    def test_partial_output_cleanup_without_retry(self):
        def cancel(cmd, out, *args, **kwargs):
            out.write_bytes(b"partial")
            raise InterruptedError()
        with (patch.object(media, "find_executable", return_value=self.task / "tela"),
              patch.object(media, "prepare_vram_for_subprocess"),
              patch.object(media, "run_output_process", side_effect=cancel) as proc):
            with self.assertRaises(InterruptedError):
                media.run_cli(self.task, [], "out.mp4")
            self.assertFalse((self.task / "out.mp4").exists())
            self.assertEqual(proc.call_count, 1)

    def test_disable_metadata_adds_only_the_tela_switch(self):
        tela = self.task / "tela"
        tela.touch()
        build = ["-i", "in.mp4", "--upscaler", "relay", "--spectral", "off"]
        comfy = lambda **flags: SimpleNamespace(args=SimpleNamespace(**flags))
        for cli_args, version, switch, looked_up in (
            (comfy(disable_metadata=False), "0.5.25", [], False),
            (comfy(), "0.5.25", [], False),
            (None, "0.5.25", [], False),  # An import of this module fails.
            (comfy(disable_metadata=True), "0.5.26", ["--metadata", "none"], True),
            (comfy(disable_metadata=True), "0.5.25", ["--metadata", "none"], True),
            (comfy(disable_metadata=True), "0.5.22", ["--metadata", "none"], True),
            # These versions stop at an unknown option. They write no metadata.
            (comfy(disable_metadata=True), "0.5.20", [], True),
        ):
            with (self.subTest(cli_args=cli_args, version=version),
                  patch.dict(sys.modules, {"comfy.cli_args": cli_args}),
                  patch.object(media, "find_executable", return_value=tela),
                  patch.object(media, "prepare_vram_for_subprocess"),
                  patch.object(media, "tela_subprocess_env"),
                  patch.object(backend, "manual_runtime_identity", return_value=(version, 5)) as identity,
                  patch.object(media, "run_output_process") as proc):
                media.run_cli(self.task, build, "out.mp4")
                self.assertEqual(proc.call_args.args[0], [str(tela), "render", *switch, *build, "-o", "out.mp4"])
                self.assertEqual(identity.called, looked_up)
