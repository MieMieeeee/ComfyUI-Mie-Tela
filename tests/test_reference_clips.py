"""Reference voices of the Ref2VA nodes, from the sockets to render.json and to ComfyUI's encoder."""
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from _comfy_stubs import load_plugin_module

latent_node = load_plugin_module("latent_node")
sampler_node = load_plugin_module("sampler_node")
sampler_v2 = load_plugin_module("sampler_v2")

V1, V2 = sampler_v2.TelaRef2VAReferences, sampler_v2.TelaRef2VAReferencesV2


def voice(value, rate=32000):
    return {"waveform": torch.full((1, 1, 1600), value / 64), "sample_rate": rate}


def frames(shade):
    """An IMAGE batch of five frames in one shade."""
    return torch.full((5, 32, 64, 3), (shade + .5) / 255)


def from_components(components):
    """ComfyUI's VideoFromComponents, where the sound is optional."""
    components = types.SimpleNamespace(**{"audio": None, **vars(components)})
    return types.SimpleNamespace(get_components=lambda: components)


def video(shade, sound=None):
    return from_components(types.SimpleNamespace(images=frames(shade), frame_rate=24, audio=sound))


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

    def process(command, output, *_args, **_kwargs):
        job = json.loads(pathlib.Path(command[2]).read_text(encoding="utf-8"))
        keys = list(job)
        media.extend((key, describe(job[key])) for key in keys[keys.index("progress_file") + 1:])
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
    return media


def encoder_inputs(references):
    """The reference arguments of ComfyUI's MiniMax H3 node in an ordinary second pass."""
    conditioner = Mock()
    conditioner.execute.return_value = types.SimpleNamespace(args=([], None))
    with (patch.object(sampler_node, "require_h3", return_value=(conditioner,)),
          patch.object(sampler_node.comfy.sd, "load_clip", create=True),
          patch.object(sampler_node, "load_vae"),
          patch.object(sampler_node, "refine_latent", return_value={})):
        sample(references, "input latent")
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


if __name__ == "__main__":
    unittest.main()
