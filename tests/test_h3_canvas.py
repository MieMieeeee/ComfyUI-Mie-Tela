import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from _comfy_stubs import load_plugin_module

canvas = load_plugin_module("h3_canvas")
v2 = load_plugin_module("sampler_v2")
latent = load_plugin_module("latent_node")


def make(n=5, **kwargs):
    return canvas.TelaH3Canvas.execute(torch.zeros(n, 32, 64, 3), **kwargs).args[0]


class CanvasTests(unittest.TestCase):
    def test_facefix_megapixels_is_appended_and_opt_in(self):
        fields = canvas.TelaH3Canvas.define_schema().inputs
        self.assertEqual([field.id for field in fields], [
            "source", "mask", "denoise", "diff_diffusion", "facefix", "invert", "grow",
            "feather", "frame_policy", "facefix_megapixels",
        ])
        self.assertEqual(fields[-1]["default"], 0)
        self.assertTrue(fields[-1]["advanced"] and fields[-1]["optional"])
        with tempfile.TemporaryDirectory() as d:
            for enabled, mp in ((False, 1.25), (True, 0), (True, None), (True, 0.2), (True, 1.25)):
                source = make(1, facefix=enabled, facefix_megapixels=mp, mask=torch.ones(1, 32, 64))
                options = source.options(Path(d))
                self.assertEqual(source.size, (64, 32, 1))
                if enabled and mp:
                    self.assertEqual(options["megapixels"], str(mp))
                else:
                    self.assertNotIn("megapixels", options)
        for value in (-1, True, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "Megapixels"):
                make(1, facefix=True, facefix_megapixels=value)

    def test_facefix_starting_sigma(self):
        schema = canvas.TelaH3Canvas.define_schema()
        denoise = next(i for i in schema.inputs if i.id == "denoise")
        self.assertEqual(denoise["default"], 0.30)
        self.assertEqual(make(facefix=True).denoise, 0.30)
        self.assertEqual(make(facefix=True, denoise=0.50).denoise, 0.50)

    def test_geometry(self):
        self.assertEqual(make(1).size, (64, 32, 1))
        for n in (5, 22, 124, 379):
            self.assertEqual(make(n).size, (64, 32, n))
        with self.assertRaisesRegex(ValueError, "32"):
            canvas.geometry(80, 32, 5)
        for n in (2, 4, 21, 120):
            with self.assertRaisesRegex(ValueError, "17"):
                make(n)
        c = make(120, frame_policy=canvas.PAD)
        self.assertEqual((c.valid, c.size), (120, (64, 32, 124)))
        for mask in (torch.zeros(2, 32, 64), torch.zeros(64, 32), torch.zeros(1, 1, 32, 64)):
            with self.assertRaisesRegex(ValueError, "mask"):
                make(mask=mask)

    def test_single_mask_and_modifiers(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            for gray in (0, 128, 255):
                c = make(1, mask=torch.full((32, 64), gray / 255), invert=True, grow=2, feather=4,
                         diff_diffusion="off", denoise=.65, facefix=True)
                opts = c.options(work)
                file, suffix = opts["mask"].split(":", 1)
                self.assertEqual(suffix, "invert:grow=2:feather=4")
                self.assertEqual([opts[k] for k in ("denoise", "diff-diffusion", "facefix")], ["0.65", "off", "on"])
                with Image.open(work / file) as image:
                    self.assertEqual(image.getpixel((0, 0)), (gray,) * 3)
            self.assertEqual(set(make(1).options(work)), {"canvas", "diff-diffusion", "denoise"})

    @unittest.skipUnless(importlib.util.find_spec("av"), "PyAV required for lossless video")
    def test_gray_mask_and_source_repeat_last_frame(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            c = make(20, mask=torch.arange(20)[:, None, None].expand(-1, 32, 64) / 255, frame_policy=canvas.PAD)
            c.source[-1].fill_(1)
            opts = c.options(work)
            for key, levels in (("mask", [*range(20), 19, 19]), ("canvas", [0] * 19 + [255] * 3)):
                path = work / opts[key]
                self.assertEqual(canvas.video_size(path), c.size)
                self.assertEqual([round(float(x[0, 0, 0])*255) for x in canvas.file_frames(path)], levels)
            self.assertTrue(make(5, mask=torch.ones(1, 32, 64)).options(work)["mask"].endswith(".png"))

    def test_trim_exact_raw_buffer(self):
        c = make(20, frame_policy=canvas.PAD)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "video.rgb"
            path.write_bytes(b"".join(bytes([i]) * (32 * 64 * 3) for i in range(22)))
            images = latent.read_canvas_rgb(path, c)
            self.assertEqual(tuple(images.shape), (20, 32, 64, 3))
            self.assertEqual(round(float(images[-1, 0, 0, 0])*255), 19)
            path.write_bytes(b"short")
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                latent.read_canvas_rgb(path, c)

    def test_v2_defaults_and_inputs(self):
        for sampler in (v2.TelaFL2VASamplerV2, v2.TelaRef2VASamplerV2):
            with patch.object(v2, "sample_h3") as sample:
                sampler.execute({}, "test")
                args = sample.call_args.kwargs
                self.assertEqual(tuple(args["samples"]["samples"].shape), (1, 24, 37, 34, 60))
                self.assertEqual(args["start_from"], "empty latent")
                c = make()
                refs = {"canvas": c}
                sampler.execute({}, "test", references=refs, width=320)
                inputs = sample.call_args.kwargs["samples"]
                self.assertEqual(tuple(inputs["samples"].shape), (1, 24, 2, 2, 4))
                sampler.execute({}, "test", samples=inputs, width=640)
                self.assertIs(sample.call_args.kwargs["samples"], inputs)
                with self.assertRaisesRegex(ValueError, "conflicts"):
                    sampler.execute({}, "test", samples=args["samples"], references=refs)
                with self.assertRaisesRegex(ValueError, "denoise"):
                    sampler.execute({}, "test", references=refs, denoise=0.)
                with self.assertRaisesRegex(ValueError, "Replay"):
                    sampler.execute({}, "test", references=refs, start_from="input latent", samples=inputs)
                with self.assertRaisesRegex(ValueError, "Connect"):
                    sampler.execute({}, "test", start_from="input latent")
                self.assertEqual(sample.call_count, 3)

    def test_canvas_outputs_only_valid_pixels_and_audio(self):
        sampler = load_plugin_module("sampler_node")
        c = make(20, frame_policy=canvas.PAD)
        model = v2.TelaH3Models.execute("model", "text", "video", "sound").args[0]
        audio = {"waveform": torch.zeros(1, 2, 32000), "sample_rate": 32000}
        with patch.object(sampler, "generate_latent", return_value=({}, audio, c.source)) as render:
            result = v2.TelaRef2VASamplerV2.execute(model, "test", references={"canvas": c})
            self.assertIs(render.call_args.kwargs["canvas"], c)
            self.assertFalse(render.call_args.kwargs["return_audio_latent"])
            video, sound, images, av = result.args
            self.assertIs(images, c.source)
            self.assertEqual(sound["waveform"].shape[-1], round(32000 * 20 / 24))
            for port in (video, av):
                self.assertIsInstance(port, sampler.ExecutionBlocker)
                self.assertIn("images", port.message)
            self.assertEqual(audio["waveform"].shape[-1], 32000)

    def test_legacy_reference_contract(self):
        self.assertNotIn("canvas", v2.TelaFL2VAReferences.execute().args[0])
        self.assertNotIn("canvas", [p.id for p in v2.TelaRef2VAReferences.define_schema().inputs])
        for cls, later in ((v2.TelaRef2VAReferencesV2, ["additional_reference_videos", "video_megapixels"]),
                           (v2.TelaFL2VAReferences, [])):
            c = make()
            self.assertIs(cls.execute(canvas=c).args[0]["canvas"], c)
            ids = [p.id for p in cls.define_schema().inputs]
            self.assertEqual(ids[ids.index("canvas") + 1], "lock_start_s")
            self.assertEqual(ids[len(ids) - len(later):], later)

    def test_canvas_without_auxiliary_picture_accepts_audio(self):
        backend = load_plugin_module("backend")
        inputs = dict(primary_picture=False, extra_picture_count=0, guide=False, audio=True)
        with self.assertRaisesRegex(ValueError, "picture"):
            backend.validate_reference_inputs("Ref2VA", **inputs)
        backend.validate_reference_inputs("Ref2VA", has_canvas=True, **inputs)
