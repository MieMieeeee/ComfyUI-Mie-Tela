import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from _comfy_stubs import load_plugin_module

ref = load_plugin_module("refmod_options")
sampler = load_plugin_module("sampler_node")
v2 = load_plugin_module("sampler_v2")


class RefModTest(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(ref.folder_paths, "get_filename_list",
                                       return_value=["a.safetensors", "dir/b.safetensors", "skip.pt"]))
        self.enterContext(patch.object(ref.folder_paths, "get_full_path_or_raise",
                                       side_effect=lambda _, name: str(self.work / name)))

    def options(self, **kwargs):
        return ref.TelaRefModOptions.execute(**kwargs).args[0]

    def test_optional_inputs_and_empty_passthrough(self):
        schema = ref.TelaRefModOptions.define_schema()
        self.assertEqual(schema.inputs[0]["options"], ["none", "a.safetensors", "dir/b.safetensors"])
        self.assertEqual([p.id for p in schema.inputs[-2:]], ["options", "refmods"])
        self.assertEqual([p["id"] for p in schema.outputs], ["options"])
        self.assertEqual(self.options(options={"cfg": 2}, strength=0, refmod="a.safetensors"), {"cfg": 2})

    def test_mixed_chain_preserves_members_weights_and_copies(self):
        video = torch.ones(1, 24, 3, 8, 8)
        member = SimpleNamespace(metadata=lambda: {"kind": "video", "latent_t": 3}, latent=video)
        previous = self.options(options={"cfg": 2}, refmod="a.safetensors", strength=0.5)
        out = self.options(options=previous, refmods=[(member, 0.75), (member, 0.75), (member, 0)],
                           refmod="a.safetensors", copies=2,
                           extra_refmods=json.dumps([dict(refmod=r"dir\b.safetensors", strength=0.4, copies=3)]))
        self.assertEqual(len(previous["refmod_entries"]), 1)
        self.assertEqual(out["cfg"], 2)
        with patch("safetensors.torch.save_file") as save:
            args = [entry.argument(self.work, i) for i, entry in enumerate(out["refmod_entries"])]
        self.assertEqual(args, [f"{self.work / 'a.safetensors'}:0.5:1",
                                f"{self.work / 'refmod-1.safetensors'}:0.75:1",
                                f"{self.work / 'refmod-2.safetensors'}:0.75:1",
                                f"{self.work / 'a.safetensors'}:1.0:2",
                                f"{self.work / 'dir/b.safetensors'}:0.4:3"])
        self.assertEqual(save.call_count, 2)
        self.assertTrue(torch.equal(save.call_args.args[0]["latent"], video))
        self.assertEqual(json.loads(save.call_args.kwargs["metadata"]["refmod_meta"]), member.metadata())

    def test_invalid_settings(self):
        for kwargs in [dict(strength=True), dict(strength=1.01), dict(strength=-0.1), dict(copies=0),
                       dict(copies=11), dict(copies=1.5), dict(extra_refmods='{}'), dict(extra_refmods='['),
                       dict(refmod="../test.safetensors"), dict(refmods=[(object(), 1)])]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.options(**kwargs)

    def test_ref2va_without_pins_forwards_options_and_keeps_sampler_inputs(self):
        opts = self.options(refmod="a.safetensors")
        keywords = dict(samples={"samples": torch.zeros(1, 24, 7, 12, 20)},
                        model=dict(checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio"),
                        prompt="test", options=opts)
        with (patch.object(sampler, "sampler_outputs"),
              patch.object(sampler, "generate_latent", return_value=({}, {}, None)) as generate):
            v2.TelaRef2VASamplerV2.execute(**keywords)
            self.assertEqual(generate.call_args.kwargs["pins"], ())
            self.assertEqual(generate.call_args.kwargs["refmods"], opts["refmod_entries"])
            with self.assertRaisesRegex(ValueError, "empty latent"):
                v2.TelaRef2VASamplerV2.execute(**keywords, start_from="input latent")
            with self.assertRaisesRegex(ValueError, "Ref2VA"):
                v2.TelaFL2VASamplerV2.execute(**keywords)
            generate.assert_called_once()
