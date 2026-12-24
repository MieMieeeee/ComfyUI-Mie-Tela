"""Tela Extend Settings cuts the anchor clip and the V2 samplers emit extend=."""
from fractions import Fraction
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from _comfy_stubs import load_plugin_module

backend = load_plugin_module("backend")
sampler_node = load_plugin_module("sampler_node")
latent_node = load_plugin_module("latent_node")
latent_worker = load_plugin_module("latent_worker")
residency = load_plugin_module("residency")
media = load_plugin_module("cli_media")
v2 = load_plugin_module("sampler_v2")
extend = load_plugin_module("extend_node")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import install  # noqa: E402

RATE = 48000


def frames(count, height=8, width=16):
    return torch.rand((count, height, width, 3))


def soundtrack(seconds, rate=RATE, channels=2):
    samples = round(seconds * rate)
    return {"waveform": torch.arange(samples * channels, dtype=torch.float32).reshape(1, channels, samples) / 1e6,
            "sample_rate": rate}


def clip(video_frames, fps=24, audio=None):
    return types.SimpleNamespace(get_components=lambda: types.SimpleNamespace(
        images=video_frames, frame_rate=Fraction(fps), audio=audio))


def write_clip(path, pictures=0, sound=(0, 8), codec="aac"):
    """Pictures up to second 8, with a keyframe every 2 s, and silence between two times."""
    import av

    with av.open(str(path), "w") as clip:
        video, track = clip.add_stream("mpeg4", rate=24), clip.add_stream(codec, rate=RATE)
        encoder = video.codec_context
        encoder.width, encoder.height, encoder.pix_fmt, encoder.gop_size = 32, 16, "yuv420p", 48
        for number in range(pictures * 24, 8 * 24):
            frame = av.VideoFrame.from_ndarray(np.zeros((16, 32, 3), np.uint8), format="rgb24")
            frame.time_base, frame.pts = Fraction(1, 24), number
            clip.mux(video.encode(frame))
        clip.mux(video.encode())
        for first in range(sound[0] * RATE, sound[1] * RATE, 1024):
            silence = av.AudioFrame.from_ndarray(np.zeros((2, 1024), np.float32), format="fltp", layout="stereo")
            silence.sample_rate, silence.time_base, silence.pts = RATE, Fraction(1, RATE), first
            clip.mux(track.encode(silence))
        clip.mux(track.encode())


class AnchorPlanTests(unittest.TestCase):
    def test_seek_uses_first_decoded_audio_time_after_empty_priming_packet(self):
        from contextlib import nullcontext
        video = types.SimpleNamespace(type="video", index=0, time_base=Fraction(1, 30), start_time=0)
        audio = types.SimpleNamespace(type="audio", index=1, time_base=Fraction(1, RATE), start_time=0,
                                      codec_context=types.SimpleNamespace(format=types.SimpleNamespace(name="fltp")))
        first = types.SimpleNamespace(pts=1440768, time=1440768 / RATE)
        packets = [
            types.SimpleNamespace(stream=video, time_base=video.time_base, pts=900, is_keyframe=True, size=1),
            types.SimpleNamespace(stream=audio, pts=1439744, size=1, decode=lambda: []),
            types.SimpleNamespace(stream=audio, pts=first.pts, size=1, decode=lambda: [first]),
        ]
        container = types.SimpleNamespace(streams=types.SimpleNamespace(video=[video], audio=[audio]),
                                          seek=lambda *a, **k: None, demux=lambda *a: packets)
        av = types.SimpleNamespace(open=lambda _: nullcontext(container))
        with patch.dict(sys.modules, av=av):
            source = types.SimpleNamespace(get_stream_source=lambda: "clip.mp4")
            self.assertEqual(extend.seek_audio_start(source, 30.0), 30.016)

    def test_tail_and_head_on_the_24_fps_timeline(self):
        self.assertEqual(extend.anchor_plan(124, 24, 39, "tail"), (list(range(85, 124)), 85))
        self.assertEqual(extend.anchor_plan(124, 24, 39, "head"), (list(range(39)), 0))
        # A 30 fps source is picked the way the guide-video path picks it, then cut.
        picks = backend.reference_frame_indices(150, 30)
        self.assertEqual(len(picks), 120)
        self.assertEqual(extend.anchor_plan(150, 30, 39, "tail"), (picks[81:], 81))
        with self.assertRaisesRegex(ValueError, "22 frames at 24 fps, fewer than the 39-frame anchor"):
            extend.anchor_plan(22, 24, 39, "tail")

    def test_audio_slices_follow_the_video_clock(self):
        track = soundtrack(124 / 24)
        part = extend.audio_slice(track, 85, 39)
        self.assertEqual(part["waveform"].shape, (1, 2, 78000))
        self.assertTrue(torch.equal(part["waveform"], track["waveform"][..., 170000:248000]))
        self.assertEqual(extend.audio_slice(track, 0, 85)["waveform"].shape[-1], 170000)
        self.assertIsNone(extend.audio_slice(None, 0, 39))
        self.assertIsNone(extend.audio_slice(soundtrack(2), 85, 39), "track ends before the anchor")
        short = extend.audio_slice(soundtrack(4), 85, 39)
        self.assertEqual(short["waveform"].shape[-1], 192000 - 170000)

    def test_a_mono_track_fills_both_channels(self):
        # FFmpeg, which reads the anchor for Tela, turns mono into stereo 3 dB quieter. It mixes 5.1 as in the source.
        mono = soundtrack(2, channels=1)
        part = extend.audio_slice(mono, 0, 24)["waveform"]
        self.assertEqual(part.shape, (1, 2, RATE))
        self.assertTrue(torch.equal(part[0, 0], mono["waveform"][0, 0, :RATE]) and torch.equal(part[0, 0], part[0, 1]))
        self.assertEqual(extend.audio_slice(soundtrack(2, channels=6), 0, 24)["waveform"].shape, (1, 6, RATE))

    @unittest.skipUnless(importlib.util.find_spec("av"), "requires PyAV")
    def test_a_cut_must_bring_the_pictures_and_the_sound(self):
        with tempfile.TemporaryDirectory(prefix="mie-tela-extend-test-") as folder:
            for name, parts, exact in (
                    ("clip.mp4", {}, True), ("clip.mkv", {}, True), ("clip.ts", {}, False),
                    ("late pictures.mkv", {"pictures": 6}, False), ("late pictures.mp4", {"pictures": 6, "sound": (0, 0)}, False),
                    ("late sound.mkv", {"sound": (6, 8)}, False),
                    ("short sound.mkv", {"sound": (0, 3)}, True), ("flac.mkv", {"codec": "flac"}, False),
                    ("pcm.mov", {"codec": "pcm_s16le"}, True)):
                with self.subTest(name):
                    path = Path(folder) / name
                    write_clip(path, **parts)
                    source = types.SimpleNamespace(get_stream_source=lambda path=path: str(path))
                    self.assertIs(extend.seek_audio_start(source, 5.0) is not None, exact)


class ExtendSettingsNodeTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="mie-tela-extend-test-")))
        self.written = []
        self.enterContext(patch.object(extend, "allocate_comfy_task_directory", return_value=self.work))
        self.enterContext(patch.object(extend, "_components_to_file",
                                       side_effect=lambda components, path: self.written.append((components, path))))
        self.enterContext(patch.object(extend, "seek_audio_start",
                                       lambda source, start: start if getattr(source, "exact", True) else None))

    def test_schema_matches_sibling_settings_nodes(self):
        schema = extend.TelaExtendSettings.define_schema()
        self.assertEqual(schema.node_id, "MieTelaExtendSettings")
        self.assertEqual(schema.category, v2.SETTINGS)
        self.assertEqual([item.id for item in schema.inputs],
                         ["source", "audio", "anchor", "frames", "at", "include_audio", "soft", "options"])
        by_id = {item.id: item for item in schema.inputs}
        self.assertEqual((by_id["frames"]["default"], by_id["frames"]["step"], by_id["frames"]["min"]), (39, 17, 5))
        self.assertEqual(by_id["anchor"]["options"], ["tail", "head"])
        self.assertTrue(by_id["audio"]["optional"])
        self.assertEqual([item["id"] for item in schema.outputs], ["options"])

    def test_image_batch_with_audio_writes_the_anchor_clip(self):
        images, track = frames(124), soundtrack(124 / 24)
        result = extend.TelaExtendSettings.execute(images, "tail", 39, 0, True, False, audio=track,
                                                   options={"vram_budget": "8gb"}).args[0]
        self.assertEqual(result["vram_budget"], "8gb")
        [spec] = result["extend"]
        self.assertEqual(spec, {
            "clip": str(self.work / "anchor.mkv"), "frames": 39, "at": 0, "include_audio": True, "soft": False,
        })
        [(anchor, path)] = self.written
        self.assertEqual(path, self.work / "anchor.mkv")
        self.assertTrue(torch.equal(anchor.images, images[85:]))
        self.assertEqual(anchor.frame_rate, Fraction(24))
        self.assertEqual(anchor.audio["waveform"].shape[-1], 78000)

    def test_video_source_head_anchor_without_audio(self):
        images = frames(150)
        result = extend.TelaExtendSettings.execute(clip(images, 30, soundtrack(5)), "head", 39, -39, False, True).args[0]
        [spec] = result["extend"]
        self.assertEqual((spec["frames"], spec["at"], spec["include_audio"], spec["soft"]), (39, -39, False, True))
        [(anchor, _)] = self.written
        self.assertIsNone(anchor.audio, "Include Audio off drops the track from the clip as well")
        self.assertTrue(torch.equal(anchor.images, images[backend.reference_frame_indices(150, 30)[:39]]))

    def test_connected_audio_replaces_the_video_track(self):
        voice = soundtrack(124 / 24, rate=16000, channels=1)
        extend.TelaExtendSettings.execute(clip(frames(124), 24, soundtrack(5)), audio=voice)
        [(anchor, _)] = self.written
        self.assertEqual(anchor.audio["sample_rate"], 16000)
        self.assertEqual(anchor.audio["waveform"].shape, (1, 2, 26000))

    def test_a_long_file_is_decoded_only_around_the_anchor(self):
        whole, decoded = torch.arange(18000.0).reshape(-1, 1, 1, 1).expand(-1, 1, 2, 3), []

        class File:
            """A 10-minute clip at 30 fps whose frames carry their own index."""
            def __init__(self, start=0, duration=0, exact=True): self.window, self.exact = (start, duration), exact
            def get_active_trim_window(self): return self.window
            def get_frame_rate(self): return Fraction(30)
            def get_frame_count(self): return len(whole)
            def as_trimmed(self, start, duration, strict_duration=True): return File(start, duration)

            def get_components(self):
                start, duration = self.window
                images = whole[round(start * 30):round((start + duration) * 30) if duration else None]
                decoded.append(len(images))
                return types.SimpleNamespace(images=images, frame_rate=Fraction(30), audio=None)

        def anchor(source=None, **settings):
            self.written.clear()
            extend.TelaExtendSettings.execute(source or File(), include_audio=False, **settings)
            return self.written[0][0].images

        picks = backend.reference_frame_indices(len(whole), 30)
        with patch.object(extend.InputImpl, "VideoFromFile", File):
            self.assertTrue(torch.equal(anchor(), whole[picks[-39:]]))
            self.assertTrue(torch.equal(anchor(anchor="head"), whole[picks[:39]]))
            self.assertEqual(decoded, [90, 120])
            # A connected AUDIO belongs to the whole clip, and a window that the user has set stays as it is.
            anchor(audio=soundtrack(600, rate=100, channels=1))
            anchor(File(10, 20))
            # After a seek in MPEG-TS the pictures would start later than the sound. The head needs no seek.
            anchor(File(exact=False))
            anchor(File(exact=False), anchor="head")
        self.assertEqual(decoded[2:], [18000, 600, 18000, 120])

    def test_a_part_without_enough_frames_falls_back_to_the_whole_clip(self):
        """ComfyUI also counts the frames that a losslessly cut MP4 hides, and trims by a clock that may not start at 0."""
        shown, decoded = torch.arange(60.0).reshape(-1, 1, 1, 1).expand(-1, 1, 2, 3), []

        class File:
            def __init__(self, window=(0, 0), hidden=0, clock=0): self.window, self.hidden, self.clock = window, hidden, clock
            def get_active_trim_window(self): return self.window
            def get_frame_rate(self): return Fraction(24)
            def get_frame_count(self): return len(shown) + self.hidden
            def as_trimmed(self, start, duration, strict_duration=True): return File((start, duration), self.hidden, self.clock)

            def get_components(self):
                start, duration = self.window
                times = self.clock + torch.arange(len(shown)) / 24
                images = shown[(times >= start - 1e-4) & (times < (start + duration if duration else 1e9))]
                decoded.append(len(images))
                return types.SimpleNamespace(images=images, frame_rate=Fraction(24), audio=None)

        with patch.object(extend.InputImpl, "VideoFromFile", File):
            short = File()
            self.assertIs(extend.anchor_part(short, 39, "tail")[0], short, "a negative time counts from the end in ComfyUI")
            for source, anchor, parts in ((File(), "tail", 1), (File(hidden=40), "tail", 2), (File(hidden=200), "tail", 2),
                                          (File(clock=20), "head", 2)):
                with self.subTest(hidden=source.hidden, clock=source.clock):
                    self.written.clear(), decoded.clear()
                    extend.TelaExtendSettings.execute(source, anchor=anchor)
                    self.assertTrue(torch.equal(self.written[0][0].images, shown[-39:] if anchor == "tail" else shown[:39]))
                    self.assertEqual(len(decoded), parts)
            with self.assertRaisesRegex(ValueError, "has 60 frames at 24 fps, fewer than the 73-frame anchor"):
                extend.TelaExtendSettings.execute(File(hidden=200), frames=73)

    def test_sound_and_pictures_of_a_partly_decoded_clip_start_together(self):
        """At 29.97 and 23.976 fps no frame falls on a whole second. Every frame and every sample carries its own time."""
        for rate in (Fraction(30), Fraction(30000, 1001), Fraction(24000, 1001)):
            times = torch.arange(930) / float(rate)
            sound = torch.arange(int(times[-1] * RATE)).double() / RATE

            class File:
                def __init__(self, start=0, duration=0): self.window = start, duration
                def get_active_trim_window(self): return self.window
                def get_frame_rate(self, rate=rate): return rate
                def get_frame_count(self): return len(times)
                def as_trimmed(self, start, duration, strict_duration=True): return File(start, duration)

                def get_components(self, rate=rate, times=times, sound=sound):
                    start = self.window[0]
                    return types.SimpleNamespace(
                        # ComfyUI's expression for the first frame of a file whose clock counts frames, such as AVI.
                        images=times[int(start / (1 / rate)):].reshape(-1, 1, 1, 1).expand(-1, 1, 1, 3), frame_rate=rate,
                        audio={"waveform": sound[round(start * RATE):].reshape(1, 1, -1), "sample_rate": RATE})

            self.written.clear()
            with self.subTest(rate=rate), patch.object(extend.InputImpl, "VideoFromFile", File):
                part = extend.anchor_part(File(), 39, "tail")[0].get_components()
                self.assertLess(len(part.images), 130)
                self.assertAlmostEqual(float(part.images[0, 0, 0, 0]), float(part.audio["waveform"][0, 0, 0]), delta=1e-4)
                extend.TelaExtendSettings.execute(File())
                anchor = self.written[0][0]
                late = float(anchor.audio["waveform"][0, 0, 0]) - float(anchor.images[0, 0, 0, 0])
                self.assertTrue(-1e-4 <= late < 1 / float(rate), late)

    def test_fast_tail_matches_full_timeline_even_after_aac_priming(self):
        for fps in (24000 / 1001, 30000 / 1001, 30):
            for count in (241, 300, 1000, 1500):
                with self.subTest(fps=fps, count=count):
                    offset = math.ceil((int(count / fps) - 3) * fps)
                    expected, start = extend.anchor_plan(count, fps, 39, "tail")
                    local, actual = extend.anchor_plan(count - offset, fps, 39, "tail", offset)
                    self.assertEqual([i + offset for i in local], expected)
                    self.assertEqual(actual, start)
        pcm = soundtrack(10, rate=48000)
        skipped = 7 * 48000 + 896
        trimmed = dict(pcm, waveform=pcm["waveform"][..., skipped:])
        self.assertTrue(torch.equal(extend.audio_slice(pcm, 201, 39)["waveform"],
                                    extend.audio_slice(trimmed, 201, 39, skipped / 48000)["waveform"]))

    def test_chained_nodes_append_their_anchors_in_order(self):
        # Tela's --extend is repeatable: a bridge locks the tail of one clip at frame 0 and the head of another at the end.
        folders = [self.work / "first", self.work / "second"]
        for folder in folders:
            folder.mkdir()
        with patch.object(extend, "allocate_comfy_task_directory", side_effect=folders):
            first = extend.TelaExtendSettings.execute(frames(124), "tail", 39, 0, False, False,
                                                      options={"vram_budget": "8gb"}).args[0]
            both = extend.TelaExtendSettings.execute(frames(60), "head", 39, -39, False, False, options=first).args[0]
        self.assertEqual(both["vram_budget"], "8gb")
        self.assertEqual([(spec["clip"], spec["at"]) for spec in both["extend"]],
                         [(str(folders[0] / "anchor.mkv"), 0), (str(folders[1] / "anchor.mkv"), -39)])
        self.assertEqual(len(first["extend"]), 1, "the upstream node's options are not mutated")
        self.assertEqual([path for _, path in self.written], [folders[0] / "anchor.mkv", folders[1] / "anchor.mkv"])

    def test_api_values_are_validated_with_hints(self):
        for changes, message in (
            ({"frames": 30}, "17 × n \\+ 5"),
            ({"frames": 4}, "17 × n \\+ 5"),
            ({"anchor": "middle"}, "tail or head"),
            ({"at": 1.5}, "integer"),
            ({"include_audio": "yes"}, "true or false"),
        ):
            settings = {"anchor": "tail", "frames": 39, "at": 0, "include_audio": True, "soft": False, **changes}
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                extend.TelaExtendSettings.execute(frames(124), **settings)
        with self.assertRaisesRegex(ValueError, "at least one frame"):
            extend.TelaExtendSettings.execute(torch.zeros((0, 8, 16, 3)))
        self.assertEqual(self.written, [])


class SamplerChecksTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="mie-tela-extend-test-")))
        self.anchor = self.work / "anchor.mkv"
        self.anchor.write_bytes(b"clip")

    def spec(self, **changes):
        return {"clip": str(self.anchor), "frames": 39, "at": 0, "include_audio": True, "soft": False,
                **changes}

    def test_only_the_plugins_own_needs_stop_the_render(self):
        check = sampler_node.validate_extend
        # A bridge: the tail of one clip at frame 0 and the head of another at the end.
        check([self.spec(), self.spec(at=-39, include_audio=False)], start_from="empty latent")
        for anchors, start_from, message in (
            ([self.spec()], "input latent", "empty latent"),
            ([self.spec(), self.spec(clip=str(self.work / "gone.mkv"))], "empty latent", "missing"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                check(anchors, start_from=start_from)

    def test_sample_h3_forwards_the_anchors_with_any_other_setting(self):
        # Tela decides which lengths, offsets and settings go together with a locked anchor.
        args = dict(samples={"samples": torch.zeros((1, 24, 37, 2, 4))}, start_from="empty latent", model_type="Ref2VA",
                    checkpoint="base", prompt="hello", sampler="euler", steps=8, denoise=1., seed=3, text_encoder="enc",
                    video_vae="video", audio_vae="audio", extend=[self.spec(frames=22, at=5), self.spec(frames=90, at=100)])
        with (patch.object(sampler_node, "generate_latent", return_value=({}, soundtrack(1), None)) as run,
              patch.object(sampler_node, "sampler_outputs")):
            canvas = types.SimpleNamespace(valid=124, size=(64, 32, 124))
            for changes, mode in (({}, "generate"), ({"spectral": "on"}, "generate"),
                                  ({"source_audio": soundtrack(124 / 24)}, "forced"), ({"canvas": canvas}, "generate")):
                with self.subTest(changes=list(changes)):
                    sampler_node.sample_h3(**{**args, **changes})
                    self.assertIs(run.call_args.kwargs["extend"], args["extend"])
                    self.assertEqual(run.call_args.kwargs["audio_mode"], mode)
            with self.assertRaisesRegex(ValueError, "empty latent"):
                sampler_node.sample_h3(**{**args, "start_from": "input latent"})
            self.assertEqual(run.call_count, 4)

    def test_a_negative_offset_counts_from_the_last_frame_that_a_padded_canvas_keeps(self):
        canvas = types.SimpleNamespace(valid=113, size=(64, 32, 124))
        anchors = [self.spec(at=at, soft=True) for at in (-39, 0, 17)]
        with (patch.object(sampler_node, "generate_latent", return_value=({}, soundtrack(1), None)) as run,
              patch.object(sampler_node, "sampler_outputs")):
            sampler_node.sample_h3(samples={"samples": torch.zeros((1, 24, 37, 2, 4))}, start_from="empty latent",
                                   model_type="FL2VA", checkpoint="base", prompt="hello", sampler="euler", steps=8,
                                   denoise=1., seed=3, text_encoder="enc", video_vae="video", audio_vae="audio",
                                   extend=anchors, canvas=canvas)
        self.assertEqual([spec["at"] for spec in run.call_args.kwargs["extend"]], [-50, 0, 17])
        self.assertEqual([spec["at"] for spec in anchors], [-39, 0, 17], "the options stay as they are")

    def test_segment_sampler_rejects_the_option(self):
        segment = load_plugin_module("segment_node")
        with self.assertRaisesRegex(ValueError, "V2 FL2VA or Ref2VA sampler"):
            segment.sample_segment({"checkpoint": "c"}, "FL2VA", "hello", {"samples": torch.zeros((1, 24, 37, 2, 4))},
                                   "empty latent", "euler", 6, 1., 3, options={"extend": [self.spec()]})

    def test_cli_renderers_reject_the_option(self):
        with self.assertRaisesRegex(ValueError, "Sampler V2"):
            media.runtime_values({"extend": [self.spec()]}, h3=True)
        with self.assertRaisesRegex(ValueError, "Sampler V2"):
            media.runtime_values({"extend": [self.spec()]})


class WorkerOptionTests(unittest.TestCase):
    JOB = dict(checkpoint="E:/h3.safetensors", text_encoder="E:/encoder.safetensors", video_vae="F:/video.safetensors",
               audio_vae="F:/audio.safetensors", tokenizer="F:/assets/tokenizer", vram_budget="12gb", sampler="euler",
               knots="1,0", loras=[])

    def test_extend_argument_follows_the_cli_spelling(self):
        self.assertEqual(latent_worker.extend_argument("D:/x/anchor.mkv", {"frames": 39, "at": 0, "include_audio": True, "soft": False}),
                         "D:/x/anchor.mkv:39")
        self.assertEqual(latent_worker.extend_argument("/tmp/a.mkv", {"frames": 90, "at": -90, "include_audio": False, "soft": True}),
                         "/tmp/a.mkv:90:at=-90:no-audio:soft")

    def test_generation_emits_extend_after_the_keyframes(self):
        job = dict(self.JOB, first_frame="D:/job/first.png",
                   extend=[{"clip": "D:/job/anchor.mkv", "frames": 39, "at": 0, "include_audio": True, "soft": False},
                           {"clip": "D:/job/next.mkv", "frames": 39, "at": -39, "include_audio": False, "soft": False}])
        options = latent_worker.generation_options(job, 5)
        first, second = options.index("extend=D:/job/anchor.mkv:39"), options.index("extend=D:/job/next.mkv:39:at=-39:no-audio")
        self.assertLess(options.index("first-frame=D:/job/first.png"), first)
        self.assertEqual(second, first + 1, "one extend= per chained anchor, in chain order")
        self.assertEqual(latent_worker.generation_options(dict(self.JOB), 5),
                         latent_worker.generation_options(dict(self.JOB, extend=[]), 5))
        self.assertIn("extend", latent_worker.WINDOWS_PATH_OPTIONS)
        self.assertIn("extend", residency.PER_RENDER_OPTIONS)
        # The recommended v0.5.25 has --extend; v0.5.20 predates it.
        self.assertIn("extend", install.runtime_features("0.5.25", 5))
        self.assertNotIn("extend", install.runtime_features("0.5.20", 5))

    def test_warm_worker_key_ignores_the_anchor(self):
        with tempfile.TemporaryDirectory(prefix="mie-tela-extend-test-") as folder:
            keys = []
            for index, clip_name in enumerate(("a.mkv", "b.mkv", None)):
                job = dict(self.JOB, extend=[{"clip": clip_name, "frames": 39, "at": 17 * index, "include_audio": True,
                                              "soft": False}] if clip_name else None)
                config = Path(folder) / f"render-{index}.json"
                config.write_text(json.dumps(job), encoding="utf-8")
                keys.append(residency.engine_configuration_key(config, 5))
            self.assertEqual(keys[0], keys[1])
            self.assertEqual(keys[0], keys[2])
            self.assertFalse(any(option.startswith("extend=") for option in keys[0].full))

    def test_a_folder_name_outside_ascii_stays_out_of_the_clip_path(self):
        # Tela v0.5.25 garbles such a name for FFmpeg. The clip and the worker both live in ComfyUI's temp folder.
        with tempfile.TemporaryDirectory(prefix="mie-tela-extend-test-") as folder:
            temp, plain = Path(folder) / "绘图" / "temp", Path(folder) / "plain.mkv"
            work, anchor = temp / "input-1", temp / "extend-1" / "anchor.mkv"
            work.mkdir(parents=True)
            anchor.parent.mkdir()
            for path in (anchor, plain):
                path.write_bytes(b"clip")
            name = latent_node.worker_file(str(anchor), work)
            self.assertTrue(name.isascii(), name)
            self.assertTrue((work / name).samefile(anchor))
            self.assertEqual(latent_node.worker_file(plain, work), str(plain.resolve()))

    def test_generate_latent_records_the_anchor_in_render_json(self):
        with tempfile.TemporaryDirectory(prefix="mie-tela-extend-test-") as folder:
            root = Path(folder)
            anchor = root / "clips" / "anchor.mkv"
            anchor.parent.mkdir()
            anchor.write_bytes(b"clip")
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

            spec = {"clip": str(anchor), "frames": 39, "at": -39, "include_audio": False, "soft": True}
            common = dict(images=[], reference_video=None, reference_audio=None, extend=[spec])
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
                self.assertEqual(captured["extend"], [{"clip": str(anchor.resolve()), "frames": 39, "at": -39,
                                                       "include_audio": False, "soft": True}])
                # Below a folder outside ASCII, the clip goes by its name relative to the worker's folder.
                temp = root / "绘图" / "temp"
                temp.mkdir(parents=True)
                (temp / "anchor.mkv").write_bytes(b"clip")
                with patch.object(latent_node.folder_paths, "get_temp_directory", return_value=str(temp)):
                    latent_node.generate_latent("h3.safetensors", "prompt", (512, 320, 124), 1, "8gb", "euler", "1,0", (),
                                                **{**common, "extend": [{**spec, "clip": str(temp / "anchor.mkv")}]})
                self.assertEqual(captured["extend"][0]["clip"], str(Path("..") / "anchor.mkv"))
                # Whatever Tela cannot combine with an anchor, its own error reaches the user.
                error = RuntimeError("original Tela diagnostic")
                with (patch.object(latent_node, "try_resident_task", side_effect=error) as run,
                      self.assertRaises(RuntimeError) as caught):
                    latent_node.generate_latent("h3.safetensors", "prompt", (512, 320, 124), 1, "8gb", "euler", "1,0", (),
                                                host_options={"spectral": "on"}, **common)
                self.assertIs(caught.exception, error)
                run.assert_called_once()
                with (patch.object(latent_node, "executable_features", return_value=install.runtime_features("0.5.20", 5)),
                      self.assertRaisesRegex(ValueError, "v0.5.22")):
                    latent_node.generate_latent("h3.safetensors", "prompt", (512, 320, 124), 1, "8gb", "euler", "1,0", (),
                                                **common)


if __name__ == "__main__":
    unittest.main()
