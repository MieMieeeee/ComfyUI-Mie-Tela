"""Reference clips of the Ref2VA nodes, from the sockets to Tela's native inputs and to ComfyUI's encoder."""
from contextlib import suppress
from io import StringIO
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import weakref

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from _comfy_stubs import load_plugin_module

latent_node = load_plugin_module("latent_node")
latent_worker = load_plugin_module("latent_worker")
sampler_node = load_plugin_module("sampler_node")
sampler_v2 = load_plugin_module("sampler_v2")

V1, V2 = sampler_v2.TelaRef2VAReferences, sampler_v2.TelaRef2VAReferencesV2


def voice(value, rate=32000):
    return {"waveform": torch.full((1, 1, 1600), value / 64), "sample_rate": rate}


def frames(shade, count=5, height=32, width=64):
    """An IMAGE batch in one shade."""
    return torch.full((count, height, width, 3), (shade + .5) / 255)


def from_components(components):
    """ComfyUI's VideoFromComponents, where the sound is optional."""
    components = types.SimpleNamespace(**{"audio": None, **vars(components)})
    return types.SimpleNamespace(get_components=lambda: components)


def video(shade, sound=None, fps=24, **size):
    return from_components(types.SimpleNamespace(images=frames(shade, **size), frame_rate=fps, audio=sound))


def sockets(prefix, clips):
    """A growing group of sockets, in text order: 0, 1, 10, 11, 2."""
    return dict(sorted((f"{prefix}_{index}", clip) for index, clip in clips.items()))


def sample(references, start_from="empty latent"):
    with (patch.object(sampler_node.InputImpl, "VideoFromComponents", from_components),
          patch.object(sampler_node, "sampler_outputs")):
        sampler_node.sample_h3(
            samples={"samples": torch.zeros(1, 24, 7, 2, 4)}, start_from=start_from, model_type="Ref2VA",
            checkpoint="h3", prompt="test", sampler="euler", steps=4, denoise=1., seed=1, text_encoder="text",
            video_vae="video", audio_vae="audio", decode_images=False, **references)


def first_pass(references, tela):
    """Generate with tela(job, output) in place of the Tela process."""
    def process(command, output, *_args, **_kwargs):
        tela(json.loads(pathlib.Path(command[2]).read_text(encoding="utf-8")), output)
        np.savez(output, latent=np.zeros((24, 2, 2, 4), np.float32), audio=np.zeros((8, 2), np.float32), audio_rate=32000)

    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        (root / "assets" / "qwen2-tokenizer").mkdir(parents=True)
        (root / "assets" / "qwen2-tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
        with (patch.object(latent_node, "find_executable", return_value=root / "tela"),
              patch.object(latent_node, "find_h3_library", return_value=root / "h3"),
              patch.object(latent_node, "resolve_weight", side_effect=lambda _kind, name, _default: root / name),
              patch.object(latent_node, "tela_subprocess_env", return_value={}),
              patch.object(latent_node, "try_resident_task", return_value=False),
              patch.object(latent_node, "run_output_process", side_effect=process)):
            sample(references)


def written_media(references):
    """What render.json says about pictures, videos and sound, in its order. Paths become (name, shape, first value)."""
    media = []

    def describe(value):
        if isinstance(value, dict):
            return {key: describe(item) for key, item in value.items()}
        if isinstance(value, list):
            return [describe(item) for item in value]
        if isinstance(value, str) and value.endswith(".npy"):
            data = np.load(value)
            return pathlib.Path(value).name, data.shape, data.flat[0].item()
        return value

    def tela(job, _output):
        keys = list(job)
        media.extend((key, describe(job[key])) for key in keys[keys.index("progress_file") + 1:])

    first_pass(references, tela)
    return media


class Rendered(Exception):
    """Ends the worker after Tela has seen its inputs."""


def native_media(references, abi=5):
    """The guides, the single sound slot and the voices that Tela reads while it renders."""
    received = types.SimpleNamespace(audio_mode=None, guides=[], sound=None, voices=[])

    def sound(pcm, samples, channels, rate):
        return types.SimpleNamespace(value=pcm[0], size=(samples, channels), rate=rate) if pcm else None

    def render(_engine, inputs, _result):
        inputs = inputs._obj  # Only the worker keeps the buffers behind these pointers alive.
        received.sound = sound(inputs.audio, inputs.audio_samples, inputs.audio_channels, inputs.audio_rate)
        for guide in inputs.guides[:inputs.guide_count] if abi >= 4 else ():
            received.guides.append(types.SimpleNamespace(
                shade=guide.rgb[0], size=(guide.frames, guide.height, guide.width), fps=guide.fps, area=guide.megapixels,
                sound=sound(guide.audio, guide.audio_samples, guide.audio_channels, guide.audio_rate)))
        if abi == 5:
            received.voices.extend(sound(voice.pcm, voice.samples, voice.channels, voice.rate)
                                   for voice in inputs.audio_refs[:inputs.audio_ref_count])
        raise Rendered

    def output_spec(_engine, spec):
        spec._obj.fps, spec._obj.latent_c, spec._obj.family = 24, 24, b"h3"
        return 0

    def tela(job, output):
        received.audio_mode = job["audio_mode"]
        library = Mock(h3_render=render, h3_get_output_spec=output_spec)
        session = Mock()
        session.load.return_value = library, abi, {4: latent_worker.InputsV4, 5: latent_worker.InputsV5}[abi]
        with patch.object(latent_worker.sys, "stderr", StringIO()), suppress(Rendered):
            latent_worker.render(job, str(output), session)

    first_pass(references, tela)
    return received


def encoder_inputs(references, on_encode=lambda: None):
    """The reference arguments of ComfyUI's MiniMax H3 node in an ordinary second pass."""
    def encode(*_args, **_kwargs):
        on_encode()
        return types.SimpleNamespace(args=([], None))

    conditioner = Mock()
    conditioner.execute.side_effect = encode
    with (patch.object(sampler_node, "require_h3", return_value=(conditioner,)),
          patch.object(sampler_node.comfy.sd, "load_clip", create=True) as load_clip,
          patch.object(sampler_node, "load_vae"),
          patch.object(sampler_node, "refine_latent", return_value={})):
        sample(references, "input latent")
    encoder, *request = conditioner.execute.call_args.args
    assert encoder is load_clip.return_value and request == ["test", 64, 32, 22], (encoder, request)
    return conditioner.execute.call_args.kwargs


class ReferenceVoicesTest(unittest.TestCase):
    def test_up_to_three_voices_write_the_same_request_as_before(self):
        clips = [voice(1), voice(2, 44100), voice(3)]
        guide = dict(reference_video=video(9, voice(4, 48000)))
        picture = [("guide", ("guide.npy", (5, 32, 64, 3), 9)), ("guide_fps", 24)]
        track = [("guide_sound", ("guide_sound.npy", (1600, 1), 4 / 64)), ("guide_sound_rate", 48000)]
        single = [("sound", ("sound.npy", (1600, 1), 1 / 64)), ("sound_rate", 32000)]

        def array(count):
            return [("audio_refs", [{"path": (f"audio-reference-{i + 1}.npy", (1600, 1), (i + 1) / 64),
                                     "rate": clips[i]["sample_rate"]} for i in range(count)])]

        def voices(count):
            return dict(reference_audio=clips[0], additional_reference_audio=sockets(
                "audio", dict(enumerate(clips[1:count]))))

        for node, settings, references, expected in (
                (V2, {}, guide, picture),
                (V2, {"video_audio": "Include", "video_megapixels": 0.0}, {**guide, "additional_reference_videos": {}},
                 picture + track),
                (V2, {}, {**guide, **voices(1)}, picture + single),
                (V2, {}, {**guide, **voices(3)}, picture + array(3)),
                (V2, {"video_audio": "Include"}, guide, picture + track),
                (V2, {"video_audio": "Include"}, {**guide, **voices(1)}, picture + track + array(1)),
                (V2, {"video_audio": "Include"}, {**guide, **voices(2)}, picture + track + array(2)),
                (V2, {"video_audio": "Include"}, {**guide, "source_audio": clips[0]}, picture + single),
                (V2, {"video_audio": "Include"}, {"reference_video": frames(9), **voices(1)}, picture + single),
                (V1, {}, guide, picture + track),
                (V1, {}, {**guide, **voices(1)}, picture + track + single),
                (V1, {}, {**guide, **voices(3)}, picture + track + array(3))):
            with self.subTest(node=node.__name__, settings=settings, references=sorted(references)):
                self.assertEqual(written_media(node.execute(**settings, **references).args[0]), expected)

    def test_only_the_v2_node_gains_voice_sockets(self):
        limits = {V1: 2, V2: 15, sampler_node.TelaRef2VASampler: 2}
        for node, maximum in limits.items():
            group = next(i for i in node.define_schema().inputs if i["id"] == "additional_reference_audio")
            with self.subTest(node=node.__name__):
                self.assertEqual((group["template"]["min"], group["template"]["max"]), (0, maximum))

    def test_voices_keep_the_socket_order_in_both_passes(self):
        # In text order, socket 10 would come before socket 2. Socket 1 and others stay empty.
        for numbers in ((), (0,), (0, 2), (0, 2, 10), (0, 2, 9, 10, 14), range(15)):
            for policy in ("Ignore", "Include"):
                with self.subTest(numbers=numbers, policy=policy):
                    clips = [voice(1), *(voice(i + 2) for i in numbers)]
                    references = V2.execute(
                        policy, reference_video=video(9, voice(40)), reference_audio=clips[0],
                        additional_reference_audio=sockets("audio", dict(zip(numbers, clips[1:])))).args[0]
                    first = dict(written_media(references))
                    if len(clips) > 1 or policy == "Include":
                        self.assertEqual([item["path"][0] for item in first["audio_refs"]],
                                         [f"audio-reference-{i + 1}.npy" for i in range(len(clips))])
                        values = [item["path"][2] for item in first["audio_refs"]]
                    else:
                        values = [first["sound"][2]]
                    self.assertEqual(values, [clip["waveform"][0, 0, 0].item() for clip in clips])
                    self.assertEqual("guide_sound" in first, policy == "Include")
                    second = encoder_inputs(references)
                    self.assertEqual(list(second["ref_audios"]), [f"ref_audio_{i}" for i in range(len(clips))])
                    for sent, clip in zip(second["ref_audios"].values(), clips):
                        self.assertIs(sent, clip)
                    self.assertEqual(second["ref_video_audios"] is not None, policy == "Include")


class ReferenceVideosTest(unittest.TestCase):
    # One letter per clip: a VIDEO with sound, a silent video or an IMAGE batch.
    KINDS = {"V": lambda number: video(number, voice(number)), "s": video, "I": frames}

    def references(self, kinds, policy="Include", voices=0, node=V2, **more):
        clips = [self.KINDS[kind](number) for number, kind in enumerate(kinds, start=1)]
        step = 1 if len(clips) > 8 else 2  # Leave empty sockets between the clips if they fit.
        return node.execute(
            **{"video_audio": policy} if node is V2 else {}, reference_video=clips[0],
            additional_reference_videos=sockets("video", {i * step: clip for i, clip in enumerate(clips[1:])}),
            reference_audio=voice(40) if voices else None,
            additional_reference_audio={"audio_0": voice(41)} if voices > 1 else {}, **more).args[0]

    def first(self, references, abi=5):
        """(video, its sound) for every guide and the standalone voices, as Tela gets them."""
        media = native_media(references, abi)
        value = lambda sound: None if sound is None else sound.value * 64
        return ([(guide.shade, value(guide.sound)) for guide in media.guides],
                [value(sound) for sound in ([media.sound] if media.sound else media.voices)])

    def second(self, references):
        """The same for ComfyUI's node, which pairs ref_video_audio_N with ref_video_N."""
        inputs = encoder_inputs(references)
        videos, tracks = inputs["ref_videos"], inputs["ref_video_audios"] or {}
        self.assertEqual(list(videos), [f"ref_video_{i}" for i in range(len(videos))])
        self.assertLessEqual(set(tracks), {f"ref_video_audio_{i}" for i in range(len(videos))})
        value = lambda sound: None if sound is None else sound["waveform"][0, 0, 0].item() * 64
        return ([(int(images[0, 0, 0, 0] * 255), value(tracks.get(f"ref_video_audio_{i}")))
                 for i, images in enumerate(videos.values())],
                [value(sound) for sound in (inputs["ref_audios"] or {}).values()])

    def test_only_the_v2_node_gains_video_sockets(self):
        inputs = {i["id"]: i for i in V2.define_schema().inputs}
        group = inputs["additional_reference_videos"]
        self.assertTrue(group["optional"])
        self.assertEqual({key: group["template"][key] for key in ("prefix", "min", "max")},
                         {"prefix": "video_", "min": 0, "max": 15})
        # Like the first socket, these take a VIDEO or an IMAGE batch.
        self.assertEqual(group["template"]["input"]["types"], inputs["reference_video"]["types"])
        for node in (V1, sampler_node.TelaRef2VASampler):
            self.assertNotIn("additional_reference_videos", [i["id"] for i in node.define_schema().inputs])

    def test_both_passes_number_all_videos_and_sounds_alike(self):
        for kinds in ("V", "s", "I", "VV", "IV", "VI", "sIV", "VsIVV", "VsIVsIVsIVsIVsIV"):
            for policy in ("Ignore", "Include"):
                for voices in range(3):
                    with self.subTest(kinds=kinds, policy=policy, voices=voices):
                        expected = ([(number, number if kind == "V" and policy == "Include" else None)
                                     for number, kind in enumerate(kinds, start=1)], [40, 41][:voices])
                        references = self.references(kinds, policy, voices)
                        self.assertEqual(self.first(references), expected)
                        self.assertEqual(self.second(references), expected)

    def test_one_voice_replaces_every_soundtrack_without_a_policy(self):
        # The original nodes store no Video Audio choice. Both passes keep their rule for all videos.
        for voices in range(3):
            with self.subTest(voices=voices):
                references = self.references("VsV", voices=voices, node=V1)
                self.assertNotIn("include_guide_audio", references)
                expected = ([(1, None if voices == 1 else 1), (2, None), (3, None if voices == 1 else 3)],
                            [40, 41][:voices])
                self.assertEqual(self.first(references), expected)
                self.assertEqual(self.second(references), expected)

    def test_keep_audio_is_the_only_sound_beside_several_videos(self):
        media = native_media(self.references("VIV", source_audio=voice(50)))
        self.assertEqual(media.audio_mode, "forced")
        self.assertEqual([(guide.shade, guide.sound) for guide in media.guides], [(1, None), (2, None), (3, None)])
        self.assertEqual((media.sound.value * 64, media.voices), (50, []))

    def test_the_first_connected_video_leads_when_its_socket_is_a_later_one(self):
        # The voice needs a picture or a video. A video on any socket will do.
        references = V2.execute("Include", reference_audio=voice(40), additional_reference_videos=sockets(
            "video", {10: video(3), 2: video(2, voice(2)), 1: None})).args[0]
        self.assertEqual(self.first(references), ([(2, 2), (3, None)], [40]))
        self.assertEqual(self.second(references), ([(2, 2), (3, None)], [40]))

    def test_each_video_keeps_its_size_length_and_sound_format(self):
        references = V2.execute(
            "Include", reference_video=video(1, voice(1, 48000)), additional_reference_videos={
                "video_0": frames(2, count=22, height=48), "video_1": video(3, voice(3, 44100), fps=12, width=32)}).args[0]
        for abi in (4, 5):
            with self.subTest(abi=abi):
                guides = native_media(references, abi).guides
                self.assertEqual([guide.size for guide in guides], [(5, 32, 64), (22, 48, 64), (10, 32, 32)])
                self.assertEqual({guide.fps for guide in guides}, {24})
                self.assertEqual([guide.sound and (guide.sound.size, guide.sound.rate) for guide in guides],
                                 [((1600, 1), 48000), None, ((1600, 1), 44100)])
        self.assertEqual([tuple(images.shape[:3]) for images in encoder_inputs(references)["ref_videos"].values()],
                         [(5, 32, 64), (22, 48, 64), (10, 32, 32)])

    def test_an_unusable_soundtrack_is_described(self):
        surround = {"waveform": torch.zeros(1, 6, 1600), "sample_rate": 48000}
        references = V2.execute("Include", reference_video=video(1, voice(1)),
                                additional_reference_videos={"video_0": video(2, surround)}).args[0]
        with self.assertRaisesRegex(ValueError, "soundtrack .* 6 channels and 1600 samples"):
            written_media(references)

    def test_generation_holds_one_decoded_video_at_a_time(self):
        decoded = []

        def clip(number):
            def decode():
                self.assertEqual([images for images in decoded if images() is not None], [])
                images = frames(number)
                decoded.append(weakref.ref(images))
                return types.SimpleNamespace(images=images, frame_rate=24, audio=None)
            return types.SimpleNamespace(get_components=decode)

        references = V2.execute(reference_video=clip(1), additional_reference_videos={
            "video_0": clip(2), "video_1": clip(3)}).args[0]
        self.assertEqual(self.first(references), ([(1, None), (2, None), (3, None)], []))
        self.assertEqual(len(decoded), 3)

    def test_cancel_takes_effect_before_the_next_video_is_decoded(self):
        class Cancelled(BaseException):
            """Stands in for ComfyUI's InterruptProcessingException."""

        decoded = []

        def clip(number):
            def decode():
                decoded.append(number)
                return types.SimpleNamespace(images=frames(number), frame_rate=24, audio=None)
            return types.SimpleNamespace(get_components=decode)

        def check():
            if len(decoded) >= pressed:
                raise Cancelled

        references = V2.execute(reference_video=clip(1), additional_reference_videos={
            "video_0": clip(2), "video_1": clip(3)}).args[0]
        for run in (self.first, self.second):
            for pressed in range(3):  # Cancel comes before the first video or while video 1 or 2 is decoded.
                with self.subTest(run=run.__name__, pressed=pressed):
                    decoded.clear()
                    with (self.assertRaises(Cancelled), patch.object(
                            latent_node.model_management, "throw_exception_if_processing_interrupted", check)):
                        run(references)
                    self.assertEqual(decoded, [1, 2][:pressed])


class ReferenceVideoAreaTest(unittest.TestCase):
    def replayed(self, clip, megapixels):
        references = V2.execute(reference_video=clip, video_megapixels=megapixels).args[0]
        return encoder_inputs(references)["ref_videos"]["ref_video_0"]

    def test_the_v2_node_ends_with_an_optional_area(self):
        self.assertLessEqual(
            {"id": "video_megapixels", "default": 0.0, "min": 0.0, "max": 16.0, "step": 0.01, "optional": True,
             "socketless": True, "advanced": True}.items(), V2.define_schema().inputs[-1].items())
        self.assertEqual(V2.execute(video_megapixels=0.0).args[0], {"include_guide_audio": False})
        self.assertEqual(V2.execute(video_megapixels=.46).args[0],
                         {"include_guide_audio": False, "video_megapixels": .46})
        for node in (V1, sampler_node.TelaRef2VASampler):
            self.assertNotIn("video_megapixels", [i["id"] for i in node.define_schema().inputs])

    def test_tela_gets_the_area_with_every_video_at_full_size(self):
        clips = dict(reference_video=video(1), additional_reference_videos={"video_0": frames(2, height=48)})
        self.assertEqual(written_media(V2.execute(video_megapixels=.46, **clips).args[0]), [
            ("guide", ("guide.npy", (5, 32, 64, 3), 1)), ("guide_fps", 24), ("guide_megapixels", .46),
            ("more_guides", [{"guide": ("guide-2.npy", (5, 48, 64, 3), 2)}])])
        for abi in (4, 5):
            for megapixels in (0.0, .46):
                with self.subTest(abi=abi, megapixels=megapixels):
                    guides = native_media(V2.execute(video_megapixels=megapixels, **clips).args[0], abi).guides
                    self.assertEqual([(guide.size, guide.area) for guide in guides],
                                     [((5, 32, 64), megapixels), ((5, 48, 64), megapixels)])

    def test_an_area_without_a_video_changes_nothing(self):
        picture = dict(reference_images={"ref_image_0": frames(1, count=1)})
        self.assertEqual(written_media(V2.execute(video_megapixels=.46, **picture).args[0]), [])
        self.assertIsNone(encoder_inputs(V2.execute(video_megapixels=.46, **picture).args[0])["ref_videos"])

    def test_a_second_pass_shrinks_each_video_to_the_size_of_the_first(self):
        # Tela: 1 MP is 1024 x 1024 pixels, and both edges are rounded to multiples of 16.
        for (width, height), megapixels, size in (
                ((640, 360), .1, (432, 240)), ((360, 640), .05, (176, 304)), ((320, 320), .01, (96, 96))):
            with self.subTest(width=width, height=height, megapixels=megapixels):
                sent = self.replayed(video(7, width=width, height=height), megapixels)
                self.assertEqual(tuple(sent.shape), (5, size[1], size[0], 3))
                torch.testing.assert_close(sent, frames(7, height=size[1], width=size[0]))
        references = V2.execute(video_megapixels=.05, reference_video=video(1, height=360, width=640),
                                additional_reference_videos={"video_0": frames(2, height=320, width=320)}).args[0]
        self.assertEqual([tuple(clip.shape) for clip in encoder_inputs(references)["ref_videos"].values()],
                         [(5, 176, 304, 3), (5, 224, 224, 3)])

    def test_a_second_pass_never_enlarges_or_copies_other_videos(self):
        images = frames(1)
        for clip in (images, from_components(types.SimpleNamespace(images=images, frame_rate=24))):
            for megapixels in (0.0, .002, .46, 16.0):
                with self.subTest(clip=type(clip).__name__, megapixels=megapixels):
                    self.assertEqual(self.replayed(clip, megapixels).data_ptr(), images.data_ptr())

    def test_shrinking_averages_pixels_and_keeps_the_frames_of_a_converted_clip(self):
        # Every frame has its own shade and one-pixel stripes around it. 48 fps becomes 24 fps.
        shades = torch.arange(40).view(-1, 1, 1, 1) / 64 + .125
        stripes = torch.tensor([-.125, .125]).repeat(128).view(1, 1, -1, 1)
        images = (shades + stripes).expand(-1, 128, -1, 3)
        clip = from_components(types.SimpleNamespace(images=images, frame_rate=48))
        sent = self.replayed(clip, 128 * 64 / 1024 ** 2)
        self.assertEqual(tuple(sent.shape), (20, 64, 128, 3))
        torch.testing.assert_close(sent, shades[::2].expand_as(sent))

    def test_a_long_video_shrinks_in_batches(self):
        resize = torch.nn.functional.interpolate
        with patch.object(torch.nn.functional, "interpolate", wraps=resize) as resized:
            shrunk = self.replayed(video(7, count=40, height=128, width=256), .01)
        sizes = [len(call.args[0]) for call in resized.call_args_list]
        self.assertEqual(sum(sizes), len(shrunk))
        self.assertGreater(len(shrunk), 16)
        self.assertLessEqual(max(sizes), 16)

    def test_a_second_pass_frees_the_source_frames_of_shrunk_videos(self):
        decoded = []

        def check():
            self.assertEqual([images for images in decoded if images() is not None], [])

        def clip(number):
            def decode():
                check()
                images = frames(number, height=128, width=256)
                decoded.append(weakref.ref(images))
                return types.SimpleNamespace(images=images, frame_rate=24, audio=None)
            return types.SimpleNamespace(get_components=decode)

        references = V2.execute(reference_video=clip(1), additional_reference_videos={
            "video_0": clip(2), "video_1": clip(3)}, video_megapixels=.01).args[0]
        encoder_inputs(references, on_encode=check)
        self.assertEqual(len(decoded), 3)


if __name__ == "__main__":
    unittest.main()
