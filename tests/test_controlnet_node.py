"""Tela ControlNet Settings writes the control media and the V2 samplers emit controlnet= and control=."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from _comfy_stubs import load_plugin_module

try:
    import av
except ImportError:
    av = None

sampler_node = load_plugin_module("sampler_node")
latent_node = load_plugin_module("latent_node")
latent_worker = load_plugin_module("latent_worker")
residency = load_plugin_module("residency")
media = load_plugin_module("cli_media")
v2 = load_plugin_module("sampler_v2")
control = load_plugin_module("controlnet_node")
from comfy_api.latest import InputImpl  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import install  # noqa: E402

MODEL = "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"


class SettingsNodeTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="mie-tela-controlnet-test-"))).resolve()
        self.model = self.work / MODEL
        self.model.write_bytes(b"cn")
        self.enterContext(patch.object(control, "allocate_comfy_task_directory", return_value=self.work))

        def full_path(category, name):
            if (category, name) == (control.MODEL_FOLDER, MODEL):
                return str(self.model)
            raise FileNotFoundError(name)

        self.enterContext(patch.object(control.folder_paths, "get_full_path_or_raise", side_effect=full_path))

    def test_schema_matches_sibling_settings_nodes(self):
        schema = control.TelaControlNetSettings.define_schema()
        self.assertEqual((schema.node_id, schema.display_name, schema.category),
                         ("MieTelaControlNetSettings", "Tela ControlNet Settings 🐑", v2.SETTINGS))
        self.assertEqual([item.id for item in schema.inputs], ["control", "model", "strength", "start", "end", "options"])
        by_id = {item.id: item for item in schema.inputs}
        self.assertEqual(by_id["model"]["options"], [control.NO_CONTROLNET])
        self.assertEqual((by_id["strength"]["default"], by_id["start"]["default"], by_id["end"]["default"]), (1.0, 0.0, 1.0))
        self.assertTrue(by_id["options"]["optional"])
        self.assertEqual([item["id"] for item in schema.outputs], ["options"])
        with patch.object(control.folder_paths, "get_filename_list", return_value=[MODEL]):
            self.assertEqual(control.controlnet_models(), [MODEL])

    def test_video_control_keeps_its_file_and_chains_the_key(self):
        clip = types.SimpleNamespace()
        with patch.object(control, "upright_video_source", return_value=self.work / "depth.mp4") as source:
            result = control.TelaControlNetSettings.execute(clip, MODEL, 1.5, 0, 0.75, options={"vram_budget": "8gb"})
        source.assert_called_once_with(clip, self.work)
        self.assertEqual(result.args[0], {"vram_budget": "8gb", "controlnet": {
            "model": str(self.model), "strength": 1.5, "start": 0.0, "end": 0.75, "control": str(self.work / "depth.mp4")}})

    def test_a_name_outside_ascii_is_copied_on_windows(self):
        original = self.work / "舞蹈深度.mp4"
        original.write_bytes(b"clip")
        for system, expected in (("nt", self.work / "control.mp4"), ("posix", original)):
            with (self.subTest(system=system), patch.object(control, "upright_video_source", return_value=original),
                  patch.object(control.os, "name", system)):
                self.assertEqual(control.write_control(types.SimpleNamespace(), self.work), expected)
        self.assertEqual((self.work / "control.mp4").read_bytes(), b"clip")

    def test_one_image_becomes_a_png_and_a_batch_a_24_fps_clip(self):
        result = control.TelaControlNetSettings.execute(torch.rand((1, 8, 16, 3)), MODEL)
        spec = result.args[0]["controlnet"]
        self.assertEqual(spec["control"], str(self.work / "control.png"))
        self.assertTrue((self.work / "control.png").is_file())
        self.assertEqual((spec["strength"], spec["start"], spec["end"]), (1.0, 0.0, 1.0))
        with patch.object(control, "_components_to_file") as write:
            result = control.TelaControlNetSettings.execute(torch.rand((22, 8, 16, 1)), MODEL)
        self.assertEqual(result.args[0]["controlnet"]["control"], str(self.work / "control.mkv"))
        components, path = write.call_args.args
        self.assertEqual((path, tuple(components.images.shape), components.frame_rate), (self.work / "control.mkv", (22, 8, 16, 3), 24))
        self.assertIsNone(components.audio)

    def test_api_values_are_validated_with_hints(self):
        image = torch.rand((1, 8, 16, 3))
        for args, message in (((image, control.NO_CONTROLNET), "model_patches"),
                              ((image, "other.safetensors"), "other.safetensors"),
                              ((torch.rand((8, 16, 3)), MODEL), "N, H, W, C")):
            with self.subTest(args=args[1:]), self.assertRaisesRegex((ValueError, FileNotFoundError), message):
                control.TelaControlNetSettings.execute(*args)

    def test_the_schedule_goes_to_tela_as_set(self):
        # Tela checks the numbers itself. Strength 0 stays an explicit value.
        image = torch.rand((1, 8, 16, 3))
        for values, sent in (((12, 0, 1), "12:0:1"), ((1.0, 0.8, 0.5), "1:0.8:0.5"), ((0, 0, 1), "0:0:1")):
            spec = control.TelaControlNetSettings.execute(image, MODEL, *values).args[0]["controlnet"]
            self.assertEqual((spec["strength"], spec["start"], spec["end"]), values)
            self.assertEqual(latent_worker.controlnet_argument("cn.safetensors", spec), f"cn.safetensors:{sent}")


# Entries a, b, c and d of the display matrix. The stored top left quarter is white: the corner where a viewer sees it.
TURNED = {"90 degrees": ((0, 1, -1, 0), (0, 1)), "270 degrees": ((0, -1, 1, 0), (1, 0)),
          "90 degrees, mirrored": ((0, 1, 1, 0), (0, 0)), "270 degrees, mirrored": ((0, -1, -1, 0), (1, 1))}
KEPT = {"0 degrees": (1, 0, 0, 1), "180 degrees": (-1, 0, 0, -1), "mirrored": (-1, 0, 0, 1)}


def write_clip(path, matrix):
    """Three frames of 32 × 16 pixels with sound. Phones store portrait clips on their side and tag the turn."""
    with av.open(str(path), "w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=30)
        encoder = stream.codec_context
        encoder.width, encoder.height, encoder.pix_fmt = 32, 16, "yuv420p"
        tone = container.add_stream("aac", rate=48000)
        pixels = np.zeros((16, 32, 3), dtype=np.uint8)
        pixels[:8, :16] = 255
        for _ in range(3):
            container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        container.mux(stream.encode())
        wave = np.sin(np.arange(4800, dtype=np.float32) / 20) / 2
        sound = av.AudioFrame.from_ndarray(np.stack([wave, -wave]), format="fltp", layout="stereo")
        sound.sample_rate = 48000
        container.mux(tone.encode(sound))
        container.mux(tone.encode())
    data = bytearray(path.read_bytes())
    a, b, c, d = (value << 16 for value in matrix)
    struct.pack_into(">9i", data, data.index(b"tkhd") + 44, a, b, 0, c, d, 0, 0, 0, 1 << 30)
    path.write_bytes(data)


def read_sound(path):
    with av.open(str(path)) as clip:
        parts = [frame.to_ndarray() for frame in clip.decode(audio=0)]
    return np.concatenate([part if len(part) == 2 else part.reshape(-1, 2).T for part in parts], axis=1)


@unittest.skipUnless(av, "requires PyAV")
class UprightClipTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="mie-tela-controlnet-test-"))).resolve()
        self.phone = self.work / "phone.mp4"

    def source(self):
        phone = self.phone

        class File:
            def get_active_trim_window(self): return (0, 0)
            def get_active_crop_rect(self): return None
            def get_stream_source(self): return str(phone)
            def get_components(self): raise AssertionError("A long clip does not fit into memory as an IMAGE batch.")

        with patch.object(InputImpl, "VideoFromFile", File):
            return media.upright_video_source(File(), self.work)

    def test_a_turned_phone_clip_is_stored_upright(self):
        for name, (matrix, corner) in TURNED.items():
            with self.subTest(name):
                write_clip(self.phone, matrix)
                path = self.source()
                self.assertEqual(path, self.work / "upright.mkv")
                with av.open(str(path)) as clip:
                    stream = clip.streams.video[0]
                    size = stream.codec_context.width, stream.codec_context.height
                    self.assertEqual((size, stream.average_rate), ((16, 32), 30))
                    frames = list(clip.decode(video=0))
                self.assertEqual([frame.rotation for frame in frames], [0, 0, 0])
                for frame in frames:
                    corners = frame.to_ndarray(format="rgb24")[8::16, 4::8, 0] > 127
                    self.assertEqual([tuple(at) for at in np.argwhere(corners)], [corner])
                np.testing.assert_allclose(read_sound(path), read_sound(self.phone), atol=1e-6)

    def test_other_clips_keep_their_own_file(self):
        for name, matrix in KEPT.items():
            with self.subTest(name):
                write_clip(self.phone, matrix)
                self.assertEqual(self.source(), self.phone)

    def test_files_that_pyav_cannot_read_are_left_to_tela(self):
        write_clip(self.phone, TURNED["90 degrees"][0])
        clip = self.phone.read_bytes()
        unknown_codec = clip.replace(b"mp4v", b"zzzz").replace(b"esds", b"zzzz")
        for name, data in {"text": b"not a video", "unknown codec": unknown_codec}.items():
            with self.subTest(name):
                self.phone.write_bytes(data)
                self.assertEqual(self.source(), self.phone)


class SamplerChecksTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="mie-tela-controlnet-test-")))
        self.clip = self.work / "control.mkv"
        self.clip.write_bytes(b"clip")
        self.model = self.work / "cn.safetensors"
        self.model.write_bytes(b"cn")

    def spec(self, **changes):
        return {"model": str(self.model), "strength": 1.0, "start": 0.0, "end": 1.0, "control": str(self.clip), **changes}

    def test_only_the_plugins_own_needs_stop_the_render(self):
        check = sampler_node.validate_controlnet
        check(self.spec(), start_from="empty latent")
        with self.assertRaisesRegex(ValueError, "empty latent"):
            check(self.spec(), start_from="input latent")
        with self.assertRaisesRegex(ValueError, "control clip is missing"):
            check(self.spec(control=str(self.work / "gone.mkv")), start_from="empty latent")

    def test_sample_h3_forwards_the_spec_with_any_other_setting(self):
        args = dict(samples={"samples": torch.zeros((1, 24, 37, 2, 4))}, start_from="empty latent", model_type="FL2VA",
                    checkpoint="base", prompt="hello", sampler="euler", steps=8, denoise=1., seed=3,
                    text_encoder="enc", video_vae="video", audio_vae="audio", controlnet=self.spec())
        with (patch.object(sampler_node, "generate_latent", return_value=({}, {}, None)) as run,
              patch.object(sampler_node, "sampler_outputs")):
            for changes in ({}, {"spectral": "on"}, {"step_cache": "liteca"}, {"force_single_pass": True}):
                with self.subTest(changes=changes):
                    sampler_node.sample_h3(**{**args, **changes})
                    self.assertIs(run.call_args.kwargs["controlnet"], args["controlnet"])
            self.assertEqual(run.call_count, 4)
            with self.assertRaisesRegex(ValueError, "empty latent"):
                sampler_node.sample_h3(**{**args, "start_from": "input latent"})
            self.assertEqual(run.call_count, 4)

    def test_v2_sampler_passes_the_chain_key(self):
        latent = {"samples": torch.zeros((1, 24, 12, 2, 4))}
        options = {"controlnet": self.spec()}
        with patch.object(v2, "sample_h3", return_value="rendered") as sample:
            self.assertEqual(v2.TelaFL2VASamplerV2.execute({"checkpoint": "c"}, "hello", latent, None, options), "rendered")
        self.assertIs(sample.call_args.kwargs["controlnet"], options["controlnet"])

    def test_segment_and_cli_renderers_reject_the_option(self):
        segment = load_plugin_module("segment_node")
        with self.assertRaisesRegex(ValueError, "V2 FL2VA or Ref2VA sampler"):
            segment.sample_segment({"checkpoint": "c"}, "FL2VA", "hello", {"samples": torch.zeros((1, 24, 37, 2, 4))},
                                   "empty latent", "euler", 6, 1., 3, options={"controlnet": self.spec()})
        for kwargs in ({"h3": True}, {}):
            with self.assertRaisesRegex(ValueError, "Sampler V2"):
                media.runtime_values({"controlnet": self.spec()}, **kwargs)


class WorkerOptionTests(unittest.TestCase):
    JOB = dict(checkpoint="E:/h3.safetensors", text_encoder="E:/encoder.safetensors", video_vae="F:/video.safetensors",
               audio_vae="F:/audio.safetensors", tokenizer="F:/assets/tokenizer", vram_budget="12gb", sampler="euler",
               knots="1,0", loras=["E:/style.safetensors:0.8:fold"])
    SCHEDULE = {"strength": 1.0, "start": 0.0, "end": 1.0}

    def test_controlnet_argument_follows_the_cli_spelling(self):
        self.assertEqual(latent_worker.controlnet_argument("D:/m/cn.safetensors", self.SCHEDULE), "D:/m/cn.safetensors:1:0:1")
        self.assertEqual(latent_worker.controlnet_argument("/m/cn.safetensors", {"strength": 1.5, "start": 0.0, "end": 0.75}),
                         "/m/cn.safetensors:1.5:0:0.75")

    def test_generation_emits_controlnet_and_control_after_extend(self):
        job = dict(self.JOB, extend=[{"clip": "D:/job/anchor.mkv", "frames": 39, "at": 0, "include_audio": True, "soft": False}],
                   controlnet_model="D:/m/cn.safetensors", controlnet=self.SCHEDULE, control="D:/job/depth.mp4")
        options = latent_worker.generation_options(job, 5)
        net, clip = options.index("controlnet=D:/m/cn.safetensors:1:0:1"), options.index("control=D:/job/depth.mp4")
        self.assertLess(options.index("extend=D:/job/anchor.mkv:39"), net)
        self.assertLess(net, clip)
        self.assertLess(clip, options.index("lora=E:/style.safetensors:0.8:fold"))
        self.assertEqual(latent_worker.generation_options(dict(self.JOB), 5),
                         latent_worker.generation_options(dict(self.JOB, controlnet_model=None, control=None), 5))
        self.assertTrue({"controlnet", "control"} <= latent_worker.WINDOWS_PATH_OPTIONS)
        self.assertIn("control", residency.PER_RENDER_OPTIONS)
        self.assertNotIn("controlnet", residency.PER_RENDER_OPTIONS)
        self.assertNotIn("controlnet", residency.WEIGHT_OPTIONS)
        # The recommended v0.5.25 has --controlnet; v0.5.19 predates it.
        self.assertIn("controlnet", install.runtime_features("0.5.25", 5))
        self.assertNotIn("controlnet", install.runtime_features("0.5.19", 5))

    def test_engine_key_tracks_the_controlnet_but_not_the_control_clip(self):
        with tempfile.TemporaryDirectory(prefix="mie-tela-controlnet-test-") as folder:
            keys = []
            for index, (model, clip) in enumerate((("a.safetensors", "x.mp4"), ("a.safetensors", "y.mp4"),
                                                   ("b.safetensors", "x.mp4"), (None, None))):
                job = dict(self.JOB, controlnet_model=model, controlnet=self.SCHEDULE if model else None, control=clip)
                config = Path(folder) / f"render-{index}.json"
                config.write_text(json.dumps(job), encoding="utf-8")
                keys.append(residency.engine_configuration_key(config, 5))
            self.assertEqual(keys[0], keys[1])
            self.assertNotEqual(keys[0], keys[2])
            self.assertNotEqual(keys[0], keys[3])
            self.assertEqual(keys[0].weights, keys[2].weights)
            self.assertEqual(keys[0].weights, keys[3].weights)
            self.assertIn("controlnet=a.safetensors:1:0:1", keys[0].full)
            self.assertFalse(any(option.startswith("control=") for option in keys[0].full))

    def test_generate_latent_records_the_controlnet_in_render_json(self):
        with tempfile.TemporaryDirectory(prefix="mie-tela-controlnet-test-") as folder:
            root = Path(folder)
            clip = root / "clips" / "control.mkv"
            clip.parent.mkdir()
            clip.write_bytes(b"clip")
            model = root / "model_patches" / "cn.safetensors"
            model.parent.mkdir()
            model.write_bytes(b"cn")
            executable = root / "runtime" / "bin" / ("tela.exe" if sys.platform == "win32" else "tela")
            executable.parent.mkdir(parents=True)
            executable.write_bytes(b"exe")
            tokenizer = root / "runtime" / "assets" / "qwen2-tokenizer"
            tokenizer.mkdir(parents=True)
            (tokenizer / "vocab.json").write_text("{}", encoding="utf-8")
            (root / "temp").mkdir()
            captured = {}

            def capture(executable_, library, config, output, *args, **kwargs):
                captured.update(json.loads(Path(config).read_text(encoding="utf-8")))
                np.savez(output, latent=np.zeros((24, 37, 2, 4), dtype=np.float32),
                         audio=np.zeros((4800, 2), dtype=np.float32), audio_rate=np.int64(48000),
                         frames=np.zeros((1, 8, 16, 3), dtype=np.uint8))
                return True

            spec = {"model": str(model), "strength": 1.5, "start": 0.0, "end": 0.75, "control": str(clip)}
            common = dict(images=[], reference_video=None, reference_audio=None, controlnet=spec)
            with (patch.object(latent_node, "find_executable", return_value=executable),
                  patch.object(latent_node, "find_h3_library", return_value=root / "runtime" / "lib" / "h3.dll"),
                  patch.object(latent_node, "executable_features", return_value=install.runtime_features("0.5.25", 5)),
                  patch.object(latent_node.folder_paths, "get_temp_directory", return_value=str(root / "temp")),
                  patch.object(latent_node.folder_paths, "get_full_path_or_raise", return_value=str(root / "h3.safetensors")),
                  patch.object(latent_node, "resolve_weight",
                               side_effect=lambda category, _selection, _default: root / f"{category}.safetensors"),
                  patch.object(latent_node, "try_resident_task", side_effect=capture)):
                latent_node.generate_latent("h3.safetensors", "prompt", (512, 320, 124), 1, "8gb", "euler", "1,0", (),
                                            **common)
                self.assertEqual(captured["controlnet_model"], str(model.resolve()))
                self.assertEqual(captured["control"], str(clip.resolve()))
                self.assertEqual(captured["controlnet"], {"strength": 1.5, "start": 0.0, "end": 0.75})
                # Below a folder outside ASCII, the clip goes by its name relative to the worker's folder.
                temp = root / "绘图" / "temp"
                temp.mkdir(parents=True)
                (temp / "control.mkv").write_bytes(b"clip")
                with patch.object(latent_node.folder_paths, "get_temp_directory", return_value=str(temp)):
                    latent_node.generate_latent("h3.safetensors", "prompt", (512, 320, 124), 1, "8gb", "euler", "1,0", (),
                                                **{**common, "controlnet": {**spec, "control": str(temp / "control.mkv")}})
                self.assertEqual(captured["control"], str(Path("..") / "control.mkv"))
                # Tela decides which settings it combines with a ControlNet, and its own error reaches the user.
                error = RuntimeError("original Tela diagnostic")
                with (patch.object(latent_node, "try_resident_task", side_effect=error) as run,
                      self.assertRaises(RuntimeError) as caught):
                    latent_node.generate_latent("h3.safetensors", "prompt", (512, 320, 124), 1, "8gb", "euler", "1,0", (),
                                                host_options={"step-cache": "liteca"}, **common)
                self.assertIs(caught.exception, error)
                run.assert_called_once()
                with (patch.object(latent_node, "executable_features", return_value=install.runtime_features("0.5.19", 5)),
                      self.assertRaisesRegex(ValueError, "v0.5.20")):
                    latent_node.generate_latent("h3.safetensors", "prompt", (512, 320, 124), 1, "8gb", "euler", "1,0", (),
                                                **common)


if __name__ == "__main__":
    unittest.main()
