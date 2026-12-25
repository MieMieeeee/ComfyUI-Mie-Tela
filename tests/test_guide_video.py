"""Reference videos are decoded and converted only as far as H3 reads them."""

from fractions import Fraction
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import Mock, patch

import numpy as np
import torch

from _comfy_stubs import load_plugin_module


latent_node = load_plugin_module("latent_node")
sampler_node = load_plugin_module("sampler_node")
RATE = 1000


class FileVideo:
    """Frame i shows the value i. Sample i of the sound is i. sound: from and to in seconds, joined without the pauses."""

    def __init__(self, times, fps, window=None, size=(2, 3), log=None, sound=((0, None),)):
        self.times, self.fps, self.window, self.size, self.sound = times, fps, window, size, sound
        self.log = [] if log is None else log

    def get_duration(self):
        return self.times[-1] + 1 / float(self.fps)

    def as_trimmed(self, start_time, duration, strict_duration=True):
        assert start_time == 0 and not strict_duration
        return FileVideo(self.times, self.fps, duration, self.size, self.log, self.sound)

    def as_cropped(self, x, y, width, height):
        return FileVideo(self.times, self.fps, self.window, (1, 1), self.log, self.sound)

    def get_components(self):
        kept = [i for i, time in enumerate(self.times) if self.window is None or time < self.window]
        self.log.append((len(kept), self.size))
        color = torch.tensor(kept, dtype=torch.float32).div(255).view(-1, 1, 1, 1).expand(-1, *self.size, 3)
        images = torch.cat((color, torch.ones(len(kept), *self.size, 1)), dim=3)  # A fourth channel holds the opacity.
        end = self.window or self.get_duration()
        samples = sum(int(max(0, min(stop or end, end) - start) * RATE) for start, stop in self.sound)
        return SimpleNamespace(images=images, frame_rate=self.fps, metadata=None, audio={
            "waveform": torch.arange(samples).view(1, 1, -1), "sample_rate": RATE} if samples else None)


def constant(seconds, fps, **more):
    return FileVideo([i / float(fps) for i in range(round(seconds * float(fps)))], fps, **more)


class GuideVideoTest(unittest.TestCase):
    def setUp(self):
        for replaced in (patch.object(latent_node.InputImpl, "VideoFromFile", FileVideo),
                         patch.object(latent_node, "has_sound", lambda video: bool(video.sound))):
            replaced.start()
            self.addCleanup(replaced.stop)

    def saved(self, video, frames, **more):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "guide.npy"
            sound = latent_node.save_guide(video, path, frames, **more)
            return np.load(path), sound

    def test_a_long_clip_gives_tela_the_same_frames_and_sound(self):
        for fps in (Fraction(24), Fraction(24000, 1001), Fraction(25), Fraction(30), Fraction(60), 12):
            for frames in (5, 22, 39):
                with self.subTest(fps=fps, frames=frames):
                    video = constant(9, fps)
                    whole = video.get_components()
                    picks = latent_node.reference_frame_indices(len(whole.images), float(fps))[:frames]
                    expected = (whole.images[picks][..., :3].clamp(0, 1) * 255).byte().numpy()
                    video.log.clear()
                    guide, sound = self.saved(video, frames)
                    np.testing.assert_array_equal(guide, expected)
                    # Tela reads the sound to the end of the output.
                    used = round(frames / 24 * RATE)
                    self.assertGreaterEqual(sound["waveform"].shape[-1], used)
                    self.assertTrue(torch.equal(sound["waveform"][..., :used], whole.audio["waveform"][..., :used]))
                    (decoded, size), = video.log
                    self.assertLessEqual(decoded, (frames / 24 + 1) * float(fps) + 1)

    def test_short_clips_and_uneven_frame_rates_are_decoded_in_full(self):
        video = constant(2, 30)
        self.assertEqual(len(self.saved(video, 39)[0]), 39)
        self.assertEqual(video.log, [(60, (2, 3))])
        # The first four seconds have only two frames per second.
        video = FileVideo([i / 2 for i in range(8)] + [4 + i / 24 for i in range(96)], 13)
        guide, sound = self.saved(video, 39)
        self.assertEqual([count for count, _ in video.log], [6, 104])
        self.assertEqual(guide[:, 0, 0, 0].tolist(), latent_node.reference_frame_indices(104, 13)[:39])

    def test_late_and_interrupted_sound_reaches_tela(self):
        part, whole = (79, (2, 3)), (270, (1, 1))
        for name, sound, decoded in (
                ("starts at 5 s", ((5, None),), [part, whole]), ("starts at 2 s", ((2, None),), [part, whole]),
                ("pauses", ((0, 1), (4, None)), [part, whole]), ("ends early", ((0, 1),), [part, whole]),
                ("starts at 0.5 s", ((.5, None),), [part]), ("none", (), [part])):
            with self.subTest(name):
                video = constant(9, 30, sound=sound)
                expected = video.get_components().audio
                video.log.clear()
                _, actual = self.saved(video, 39)
                self.assertEqual(video.log, decoded)
                if expected is None:
                    self.assertIsNone(actual)
                else:
                    used = round(39 / 24 * RATE)
                    self.assertTrue(torch.equal(actual["waveform"][..., :used], expected["waveform"][..., :used]))
                # Nothing more is decoded for a sound that is not used.
                video.log.clear()
                self.saved(video, 39, sound=False)
                self.assertEqual(video.log, [part])

    def test_other_videos_are_only_cut(self):
        parts = constant(9, 24).get_components()
        video = SimpleNamespace(get_components=Mock(return_value=parts), as_trimmed=Mock(), as_cropped=Mock())
        guide, sound = self.saved(video, 22)
        self.assertEqual(guide[:, 0, 0, 0].tolist(), list(range(22)))
        self.assertIs(sound, parts.audio)
        video.as_trimmed.assert_not_called()
        self.assertEqual(sampler_node.video_at_h3_fps(parts, 22).data_ptr(), parts.images.data_ptr())

    def test_multi_file_replay_decodes_on_demand_with_paired_whole_audio(self):
        for include in (True, False):
            guides = [constant(9, 24, sound=()), constant(9, 30), constant(9, 24)]
            videos, tracks = sampler_node.replay_guides(guides, 39, 0, include)
            self.assertEqual(list(videos), ["ref_video_0", "ref_video_1", "ref_video_2"])
            self.assertEqual(list(tracks), ["ref_video_audio_1", "ref_video_audio_2"] if include else [])
            for track in tracks.values():
                self.assertEqual(track["waveform"].shape[-1], 9000)
            self.assertEqual([v.log for v in guides], [[], [(270, (1, 1))], [(216, (1, 1))]] if include else [[], [], []])
            refs = []
            for i, (key, images) in enumerate(videos.items()):
                self.assertTrue(all(ref() is None for ref in refs))
                self.assertEqual(key, f"ref_video_{i}")
                indices = [int(j * float(guides[i].fps) / 24) for j in range(39)]
                self.assertEqual((images[:, 0, 0, 0] * 255).round().int().tolist(), indices)
                refs.append(weakref.ref(images))
                del images
            self.assertTrue(all(ref() is None for ref in refs))
            self.assertEqual([v.log[-1][0] for v in guides], [63, 79, 63])

    def test_multi_file_replay_accepts_batches_and_checks_cancel_between_files(self):
        batch = constant(1, 24).get_components()
        videos, tracks = sampler_node.replay_guides(
            [constant(9, 24), SimpleNamespace(get_components=lambda: batch), constant(9, 30)], 22, 0, False)
        self.assertFalse(tracks)
        self.assertEqual(videos["ref_video_1"].data_ptr(), batch.images.data_ptr())
        with patch.object(latent_node.model_management, "throw_exception_if_processing_interrupted", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                videos["ref_video_2"]

    def test_the_second_pass_keeps_the_whole_sound(self):
        conditioner = Mock()
        conditioner.execute.return_value.args = ("conditions",)
        part, whole = (79, (2, 3)), (270, (1, 1))
        for include, sound, decoded in ((True, ((0, None),), [part, whole]), (True, (), [part]), (False, ((5, None),), [part])):
            with (self.subTest(include=include, sound=sound), patch.object(sampler_node, "require_h3", return_value=(conditioner,)),
                  patch.object(sampler_node, "resolve_weight"), patch.object(sampler_node, "load_vae"),
                  patch.object(sampler_node.comfy.sd, "CLIPType", SimpleNamespace(MINIMAX=1), create=True),
                  patch.object(sampler_node.comfy.sd, "load_clip", create=True, return_value="text encoder"),
                  patch.object(sampler_node.folder_paths, "get_folder_paths", create=True)):
                video = constant(9, 30, sound=sound)
                sampler_node.encode_conditions(
                    "Ref2VA", (64, 64, 39), "", None, None, [], video, None, text_encoder="", video_vae="",
                    audio_vae="", include_guide_audio=include)
                self.assertEqual(conditioner.execute.call_args.args[0], "text encoder")
                references = conditioner.execute.call_args.kwargs
                frames = references["ref_videos"]["ref_video_0"]
                self.assertEqual((frames[:, 0, 0, 0] * 255).round().int().tolist(), [int(i * 30 / 24) for i in range(39)])
                self.assertEqual(video.log, decoded)
                if include and sound:
                    self.assertEqual(references["ref_video_audios"]["ref_video_audio_0"]["waveform"].shape[-1], 9000)
                else:
                    self.assertIsNone(references["ref_video_audios"])

    def test_the_first_pass_reads_only_the_sound_it_uses(self):
        class Reached(Exception):
            pass

        with TemporaryDirectory() as folder:
            tokenizer = Path(folder) / "assets" / "qwen2-tokenizer"
            tokenizer.mkdir(parents=True)
            (tokenizer / "vocab.json").touch()
            for include in (True, False):
                with (self.subTest(include=include), patch.object(latent_node, "find_executable"),
                      patch.object(latent_node, "find_h3_library"),
                      patch.object(latent_node, "runtime_root", return_value=Path(folder)),
                      patch.object(latent_node.folder_paths, "get_temp_directory", return_value=folder),
                      patch.object(latent_node, "save_guide", side_effect=Reached) as save_guide):
                    with self.assertRaises(Reached):
                        latent_node.generate_latent("h3", "prompt", (320, 512, 39), 1, "auto", "euler", "1,0", (), [],
                                                    "video", None, include_guide_audio=include)
                    self.assertEqual(save_guide.call_args.args[::2], ("video", 39))
                    self.assertIs(save_guide.call_args.kwargs["sound"], include)


class SoundTrackTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("av"), "PyAV required to write the files")
    def test_the_audio_track_of_a_file_is_found(self):
        import av

        with TemporaryDirectory() as folder:
            for sound in (False, True):
                path = Path(folder) / f"{sound}.mkv"
                with av.open(str(path), "w") as file:
                    picture = file.add_stream("ffv1", rate=24, width=32, height=32, pix_fmt="bgr0")
                    track = file.add_stream("pcm_s16le", rate=8000, layout="mono") if sound else None
                    file.mux(picture.encode(av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), np.uint8), format="rgb24")))
                    if track is not None:
                        samples = av.AudioFrame.from_ndarray(np.zeros((1, 800), np.int16), format="s16", layout="mono")
                        samples.sample_rate = 8000
                        file.mux(track.encode(samples))
                    for stream in file.streams:
                        file.mux(stream.encode(None))
                self.assertIs(latent_node.has_sound(SimpleNamespace(get_stream_source=lambda: str(path))), sound)


if __name__ == "__main__":
    unittest.main()
