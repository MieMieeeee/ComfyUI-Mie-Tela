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

backend = load_plugin_module("backend")
nodes = load_plugin_module("nodes")
sampler_node = load_plugin_module("sampler_node")
latent_node = load_plugin_module("latent_node")
refine_node = load_plugin_module("refine_node")


class SamplerNodeTest(unittest.TestCase):
    def test_v2_sampler_owns_sampling_controls_and_forwards_chained_settings(self):
        v2 = load_plugin_module("sampler_v2")
        schema = v2.TelaFL2VASamplerV2.define_schema()
        self.assertEqual([port["id"] for port in schema.inputs], [
            "model", "prompt", "samples", "references", "options", "start_from", "seed", "steps", "sampler",
            "scheduler", "denoise", "video_shift", "audio_shift", "sigmas", "sampler_override",
        ])
        self.assertTrue(schema.inputs[1]["force_input"])
        model = v2.TelaH3Models.execute("ckpt", "encoder", "video", "audio").args[0]
        settings = v2.TelaRuntimeSettings.execute(vram_budget="8gb").args[0]
        windows = v2.TelaWindowSettings.execute(window_frames=124, window_overlap=22, window_blend="warmup",
                                                warmup_steps=4, carry_frames=5, options=settings).args[0]
        with patch.object(v2, "sample_h3") as sample:
            v2.TelaFL2VASamplerV2.execute(model, "hello", "latent", {"last_frame": "image"}, windows,
                                         seed=123, steps=4, denoise=0.4)
            inputs = sample.call_args.kwargs
        self.assertEqual((inputs["checkpoint"], inputs["seed"], inputs["last_frame"]), ("ckpt", 123, "image"))
        self.assertEqual((inputs["steps"], inputs["denoise"], inputs["vram_budget"]), (4, 0.4, "8gb"))
        self.assertEqual(inputs["window_settings"], {"window_frames": 124, "window_overlap": 22,
                                                     "window_blend": "warmup:4:5", "window_rope": "local"})
        self.assertNotIn("window_settings", settings)

    def test_v2_without_options_uses_existing_defaults(self):
        v2 = load_plugin_module("sampler_v2")
        with patch.object(v2, "sample_h3") as sample:
            v2.TelaRef2VASamplerV2.execute({}, "hello", "latent")
        calls = sample.call_args.kwargs
        self.assertEqual(calls["model_type"], "Ref2VA")
        self.assertTrue(calls["strict_runtime_options"])
        self.assertEqual((calls["start_from"], calls["sampler"], calls["steps"], calls["denoise"], calls["seed"]),
                         ("empty latent", "euler", 6, 1.0, 66))
        self.assertNotIn("window_settings", calls)

    def test_v2_default_options_chain_keeps_automatic_runtime_and_preview_off(self):
        v2 = load_plugin_module("sampler_v2")
        runtime = v2.TelaRuntimeSettings.execute(vram_budget="auto", attention_mode="default", vae_tileshare=False).args[0]
        windows = v2.TelaWindowSettings.execute(options=runtime).args[0]
        preview = v2.TelaPreviewSettings.execute(options=windows).args[0]
        self.assertEqual(preview["vram_budget"], "auto")
        self.assertEqual(preview["attention_mode"], "default")
        self.assertFalse(preview["force_single_pass"])
        self.assertEqual(preview["window_settings"], dict(window_frames=0, window_overlap=0,
                                                         window_blend="auto", window_rope="local"))
        self.assertFalse(preview["live_preview"])
        self.assertTrue(v2.TelaPreviewSettings.execute(live_preview=True, options=windows).args[0]["live_preview"])

    def test_runtime_update_changes_cache_keys_without_changing_workflow_inputs(self):
        classes = (sampler_node.TelaFL2VASampler, sampler_node.TelaRef2VASampler, sampler_node.TelaH3Sampler,
                   nodes.TelaRender, latent_node.TelaPikaLatent, refine_node.TelaRefineLatent)
        with tempfile.TemporaryDirectory() as directory:
            old = pathlib.Path(directory) / "tela-v0.4.8" / "tela.exe"
            new = pathlib.Path(directory) / "tela-v0.5.1" / "tela.exe"
            for executable in (old, new):
                executable.parent.mkdir()
                executable.write_bytes(b"tela")
            with (patch.object(backend, "find_executable", return_value=old) as executable,
                  patch.object(backend, "find_h3_library", side_effect=FileNotFoundError)):
                previous = [node.fingerprint_inputs() for node in classes]
                executable.return_value = new
                current = [node.fingerprint_inputs() for node in classes]
                self.assertEqual(current, [node.fingerprint_inputs() for node in classes])
            for key, updated in zip(previous, current):
                self.assertNotEqual(key, updated)

    def test_legacy_refine_passes_absolute_weights_with_lora_from_task_directory(self):
        video = torch.zeros((1, 24, 7, 12, 20))
        checkpoint = pathlib.Path("models/diffusion_models/h3.safetensors")
        lora = pathlib.Path("models/loras/taomate.safetensors")
        with tempfile.TemporaryDirectory() as directory:
            task = pathlib.Path(directory)
            with (
                patch.object(refine_node, "find_executable", return_value=task / "tela.exe"),
                patch.object(refine_node, "allocate_comfy_task_directory", return_value=task),
                patch.object(refine_node.folder_paths, "get_full_path_or_raise", side_effect=[str(lora), str(checkpoint)]),
                patch.object(refine_node, "build_request", return_value={}),
                patch.object(refine_node, "save_file"),
                patch.object(refine_node, "run_output_process") as render,
                patch.object(refine_node, "load_file", return_value={"video": video.squeeze(0)}),
            ):
                refine_node.TelaRefineLatent.execute(
                    {"samples": video}, [], checkpoint.name, lora.name, .75, 3, .2, 1, "auto",
                )
            command = render.call_args.args[0]
            self.assertEqual(render.call_args.kwargs["cwd"], task)
            self.assertEqual(command[command.index("--checkpoint") + 1], str(checkpoint.resolve()))
            self.assertEqual(command[-2:], ["--lora", f"{lora.resolve()}:0.75:branch"])

    def test_advanced_widgets_are_optional_and_keep_their_order(self):
        for node in (sampler_node.TelaFL2VASampler, sampler_node.TelaRef2VASampler):
            with self.subTest(node=node.__name__):
                schema = node.define_schema()
                new_ids = {"audio_shift", "custom_vram_budget", "live_preview", "additional_reference_audio",
                           "preview_interval", "preview_size", "preview_frames", "preview_fps", "preview_decoder",
                           "lock_first_frame", "lock_last_frame", "persona_pack", "residency_policy"}
                old_inputs = [port for port in schema.inputs if port["id"] not in new_ids]
                self.assertEqual(schema.inputs[:len(old_inputs)], old_inputs)
                self.assertEqual([port["id"] for port in old_inputs[-7:-4]],
                                 ["source_audio", "vae_tileshare", "force_single_pass"])
                for port in old_inputs[-6:-4]:
                    self.assertTrue(port["optional"])
                    self.assertTrue(port["socketless"])
                    self.assertIs(port["default"], False)
                self.assertEqual([port["id"] for port in old_inputs[-4:]],
                                 ["sigmas", "sampler_override", "attention_mode", "scheduler"])
                self.assertTrue(all(port["optional"] for port in schema.inputs[len(old_inputs):]))
                self.assertEqual(old_inputs[-2]["default"], "default")
                self.assertEqual(old_inputs[-1]["default"], "default")
                self.assertIn("karras", old_inputs[-1]["options"])
                defaults = {port["id"]: port.get("default") for port in schema.inputs}
                self.assertEqual(defaults["audio_shift"], 3.0)
                self.assertEqual(defaults["custom_vram_budget"], "")
                self.assertIs(defaults["live_preview"], False)
                self.assertNotIn("output_av_latent", defaults)
                self.assertEqual([defaults.get(key) for key in (
                    "preview_interval", "preview_size", "preview_frames", "preview_fps", "preview_decoder",
                )], [1.0, 256, 1, 12, "Latent2RGB"])
                method = next(port for port in schema.inputs if port["id"] == "sampler")
                self.assertEqual(method["options"], ["euler", "lcm", "pika_6", "piflow"])
                self.assertEqual([port["id"] for port in schema.outputs], ["video_latent", "audio", "images", "av_latent"])
        legacy = sampler_node.TelaH3Sampler.define_schema()
        self.assertEqual(legacy.inputs[-1]["id"], "source_audio")
        self.assertEqual([port["id"] for port in legacy.outputs], ["video_latent", "audio"])

    def test_av_latent_is_available_by_default_and_reuses_input_audio_latent(self):
        video = torch.ones((1, 24, 17, 2, 2))
        latent = {"samples": video}
        audio = {"waveform": torch.zeros((1, 2, 74667)), "sample_rate": 32000}
        images = torch.ones((56, 2, 2, 3))
        encoded = torch.ones((1, 32, 2, 94))
        encode = Mock(return_value=types.SimpleNamespace(args=({"samples": encoded},)))
        audio_nodes = types.ModuleType("comfy_extras.nodes_audio")
        audio_nodes.VAEEncodeAudio = types.SimpleNamespace(execute=encode)
        nested = types.ModuleType("comfy.nested_tensor")
        nested.NestedTensor = lambda tensors: types.SimpleNamespace(is_nested=True, tensors=tensors)
        with (
            patch.dict(sys.modules, {"comfy.nested_tensor": nested, "comfy_extras.nodes_audio": audio_nodes}),
            patch.object(sampler_node, "load_vae", return_value=Mock()) as load,
        ):
            enabled = sampler_node.sampler_outputs(latent, audio, "video", return_images=True, images=images,
                                                    audio_vae="audio")
            self.assertEqual(enabled.args[:3], (latent, audio, images))
            self.assertIs(enabled.args[3]["samples"].tensors[0], video)
            self.assertEqual(enabled.args[3]["samples"].tensors[1].shape[-1], 93)
            reused = sampler_node.sampler_outputs(latent, audio, "video", return_images=True, images=images,
                                                   audio_latent=encoded[..., :93])
            self.assertTrue(torch.equal(reused.args[3]["samples"].tensors[1], encoded[..., :93]))
            encode.assert_called_once()
            load.assert_called_once()

    def test_av_encoding_error_only_blocks_av_output(self):
        latent = {"samples": torch.ones((1, 24, 17, 2, 2))}
        audio = {"waveform": torch.zeros((1, 2, 74400)), "sample_rate": 32000}
        images = torch.ones((56, 2, 2, 3))
        with patch.object(sampler_node, "make_av_latent", side_effect=ValueError("wrong audio VAE")):
            out = sampler_node.sampler_outputs(latent, audio, "video", return_images=True, images=images)
        self.assertEqual(out.args[:3], (latent, audio, images))
        self.assertIn("wrong audio VAE", out.args[3].message)

    def test_empty_latent_with_zero_denoise_packages_keep_audio_waveform(self):
        video = torch.zeros((1, 24, 17, 2, 2))
        empty_audio = torch.zeros((1, 32, 2, 93))
        samples = {"samples": types.SimpleNamespace(is_nested=True, tensors=(video, empty_audio))}
        keep_audio = {"waveform": torch.ones((1, 2, 74400)), "sample_rate": 32000}
        with patch.object(sampler_node, "sampler_outputs") as outputs:
            sampler_node.TelaFL2VASampler.execute(
                samples=samples, start_from="empty latent", checkpoint="ckpt", prompt="test", sampler="euler",
                steps=3, denoise=0.0, seed=1, text_encoder="text", video_vae="video", audio_vae="audio",
                source_audio=keep_audio,
            )
        self.assertIsNone(outputs.call_args.kwargs["audio_latent"])
        self.assertTrue(torch.equal(outputs.call_args.args[1]["waveform"], keep_audio["waveform"]))

    def test_comfy_sampler_is_resolved_by_implementation_and_preserves_errors(self):
        native_names = {name: types.SimpleNamespace(sampler_function=object(), extra_options={}, inpaint_options={})
                        for name in ("euler", "lcm", "res_multistep")}
        comfy_samplers = types.SimpleNamespace(sampler_object=native_names.__getitem__)
        with patch.object(sampler_node.comfy, "samplers", comfy_samplers, create=True):
            self.assertEqual(sampler_node.tela_sampler_name(native_names["lcm"]), "lcm")
            self.assertEqual(sampler_node.tela_sampler_name(native_names["res_multistep"]), "res_multistep")
            with self.assertRaisesRegex(ValueError, "euler.*lcm"):
                sampler_node.tela_sampler_name(types.SimpleNamespace(sampler_function=object()))
            configured = types.SimpleNamespace(**vars(native_names["euler"]))
            configured.inpaint_options = {"random": True}
            with self.assertRaisesRegex(ValueError, "euler.*lcm"):
                sampler_node.tela_sampler_name(configured)

    def test_custom_budget_precedence_and_validation(self):
        self.assertEqual(sampler_node.effective_vram_budget("12gb", " 7230MiB "), "7230mb")
        self.assertEqual(sampler_node.effective_vram_budget("32gb", ""), "32gb")
        for invalid in ("32", "0gb", "12G", "1048577mb"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "budget"):
                sampler_node.effective_vram_budget("auto", invalid)

    def test_reference_audio_retains_original_port_and_compacts_extras(self):
        audio = object()
        second = object()
        third = object()
        self.assertEqual(sampler_node.ordered_reference_audio(audio, {"audio_1": third, "audio_0": second}),
                         (audio, second, third))
        self.assertEqual(sampler_node.ordered_reference_audio(None, {"audio_1": third}), (third,))

    def test_ref2va_generation_keeps_nine_reference_pictures_with_frame_locks(self):
        pictures = [torch.full((1, 8, 8, 3), index / 10) for index in range(9)]
        first, last = torch.full((1, 8, 8, 3), 0.7), torch.full((1, 8, 8, 3), 0.9)
        with (patch.object(sampler_node, "sampler_outputs"),
              patch.object(sampler_node, "generate_latent", return_value=({}, {}, None)) as generate):
            sampler_node.TelaRef2VASampler.execute(
                samples={"samples": torch.zeros((1, 24, 47, 54, 30))}, start_from="empty latent",
                checkpoint="h3", prompt="test", sampler="euler", steps=8, denoise=1.0, seed=1, vram_budget="auto",
                reference_images={f"ref_image_{i}": picture for i, picture in enumerate(pictures)},
                lock_first_frame=first, lock_last_frame=last,
                text_encoder="text", video_vae="video", audio_vae="audio",
            )
        args, kwargs = generate.call_args
        self.assertEqual([id(image) for image in args[8]], [id(image) for image in (*pictures, first, last)])
        self.assertEqual(kwargs["pins"], [None] * 9 + [0, 157])
        self.assertEqual(kwargs["refmods"], ())
        self.assertIsNone(args[11])

    def test_ref2va_generation_keeps_raw_pictures_with_an_explicit_persona_pack(self):
        picture, first = torch.zeros((1, 8, 8, 3)), torch.ones((1, 8, 8, 3))
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(sampler_node, "sampler_outputs"),
              patch.object(sampler_node, "generate_latent", return_value=({}, {}, None)) as generate):
            pack = pathlib.Path(directory) / "hero.safetensors"
            pack.touch()
            sampler_node.TelaRef2VASampler.execute(
                samples={"samples": torch.zeros((1, 24, 7, 12, 20))}, start_from="empty latent",
                checkpoint="h3", prompt="test", sampler="euler", steps=8, denoise=1.0, seed=1, vram_budget="auto",
                reference_images={"ref_image_0": picture}, lock_first_frame=first, persona_pack=str(pack),
                text_encoder="text", video_vae="video", audio_vae="audio",
            )
            args, kwargs = generate.call_args
            self.assertEqual([id(image) for image in args[8]], [id(picture), id(first)])
            self.assertEqual(kwargs["pins"], [None, 0])
            self.assertEqual(kwargs["refmods"], (pack.resolve(),))

    def test_ref2va_generation_without_locks_keeps_reference_pictures(self):
        picture = torch.full((1, 8, 8, 3), 0.1)
        with (patch.object(sampler_node, "sampler_outputs"),
              patch.object(sampler_node, "generate_latent", return_value=({}, {}, None)) as generate):
            sampler_node.TelaRef2VASampler.execute(
                samples={"samples": torch.zeros((1, 24, 7, 12, 20))}, start_from="empty latent",
                checkpoint="h3", prompt="test", sampler="euler", steps=8, denoise=1.0, seed=1, vram_budget="auto",
                reference_images={"ref_image_0": picture}, text_encoder="text", video_vae="video", audio_vae="audio",
            )
        self.assertIs(generate.call_args.args[8][0], picture)
        self.assertEqual((generate.call_args.kwargs["pins"], generate.call_args.kwargs["refmods"]), ((), ()))

    def test_ref2va_refinement_adds_locked_frames_as_guides(self):
        first = torch.full((1, 8, 8, 3), 0.7)
        latent = {"samples": torch.ones((1, 24, 7, 12, 20))}
        with (patch.object(sampler_node, "sampler_outputs"),
              patch.object(sampler_node, "encode_conditions", return_value=([("cond", {})], Mock())),
              patch.object(sampler_node, "add_frame_guides", return_value=[("guided", {})]) as guides,
              patch.object(sampler_node, "refine_latent", return_value=latent) as refine):
            sampler_node.TelaRef2VASampler.execute(
                samples=latent, start_from="input latent", checkpoint="h3", prompt="test", sampler="euler",
                steps=3, denoise=0.2, seed=1, vram_budget="auto", lock_first_frame=first,
                reference_images={"ref_image_0": torch.zeros((1, 8, 8, 3))},
                text_encoder="text", video_vae="video", audio_vae="audio",
            )
        self.assertIs(guides.call_args.args[2], first)
        self.assertIsNone(guides.call_args.args[3])
        self.assertEqual(refine.call_args.args[2], [("guided", {})])

    def test_v2_ref2va_references_forward_frame_locks(self):
        v2 = load_plugin_module("sampler_v2")
        ports = v2.TelaRef2VAReferences.define_schema().inputs
        self.assertEqual([port["id"] for port in ports[-3:]], ["lock_first_frame", "lock_last_frame", "persona_pack"])
        self.assertEqual([port["display_name"] for port in ports[-3:-1]], ["First Frame", "Last Frame"])
        v1 = {port["id"]: port for port in sampler_node.TelaRef2VASampler.define_schema().inputs}
        self.assertEqual(v1["lock_first_frame"]["display_name"], "First Frame (Ref2VA)")
        references = v2.TelaRef2VAReferences.execute(lock_last_frame="last", persona_pack="hero").args[0]
        self.assertEqual(references, {"frame_locks": (None, "last"), "persona_pack": "hero"})
        self.assertNotIn("frame_locks", v2.TelaRef2VAReferences.execute().args[0])

    def test_connected_sigmas_take_precedence_over_zero_denoise_widget(self):
        with (patch.object(sampler_node, "sampler_outputs"),
              patch.object(sampler_node, "generate_latent", return_value=({}, {}, None)) as generate):
            sampler_node.TelaFL2VASampler.execute(
                samples={"samples": torch.zeros((1, 24, 7, 12, 20))}, start_from="empty latent",
                checkpoint="h3", prompt="test", sampler="piflow", steps=6, denoise=0.0, seed=1,
                vram_budget="auto", sigmas=torch.tensor([1, 0.5, 0]),
                text_encoder="text", video_vae="video", audio_vae="audio",
            )
        generate.assert_called_once()
        self.assertEqual(generate.call_args.args[5:7], ("piflow", "1,0.5,0"))

    def test_load_vae_caches_instances_and_explains_int8_convrot_failure(self):
        fake_vae = Mock()
        fake_vae.throw_exception_if_invalid = Mock()
        cache = {}
        with patch.object(sampler_node, "resolve_weight", return_value=pathlib.Path("F:/vae/minimax_h3_video_vae_fp16.safetensors")), \
             patch.object(sampler_node.comfy.utils, "load_torch_file", return_value=({}, {}), create=True) as load_fn, \
             patch.object(sampler_node.comfy.sd, "VAE", return_value=fake_vae, create=True):
            first = sampler_node.load_vae("fp16.safetensors", "default.safetensors", cache=cache)
            second = sampler_node.load_vae("fp16.safetensors", "default.safetensors", cache=cache)
            self.assertIs(first, second)
            load_fn.assert_called_once()

        with patch.object(sampler_node, "resolve_weight", return_value=pathlib.Path("F:/vae/minimax_h3_video_vae_int8_convrot.safetensors")), \
             patch.object(sampler_node.comfy.utils, "load_torch_file", side_effect=RuntimeError("unsupported quant"), create=True):
            with self.assertRaisesRegex(ValueError, "FP16 H3 Video VAE"):
                sampler_node.load_vae("int8.safetensors", "default.safetensors")

    def test_two_submissions_latent_only_then_images_connected_returns_real_frames(self):
        # Simulate ComfyUI's input-signature cache across two runs:
        # Run 1 only reads video_latent (slot 0); Run 2 wires images (slot 2) without changing sampler inputs.
        cache = {}
        empty_latent = {"samples": torch.zeros((1, 24, 12, 32, 20))}
        expected_frames = torch.full((39, 512, 320, 3), 0.5, dtype=torch.float32)
        expected_audio = {"waveform": torch.zeros((1, 2, 52000)), "sample_rate": 32000}

        def run_with_comfy_cache(cache_key, run_fn):
            if cache_key not in cache:
                cache[cache_key] = run_fn()
            return cache[cache_key]

        with patch.object(sampler_node, "generate_latent", return_value=(
            {"samples": torch.ones((1, 24, 12, 32, 20))}, expected_audio, expected_frames,
        )) as gen_mock:
            key = ("FL2VA", "empty latent", "ckpt.safetensors", "hello", "euler", 6, 1.0, 66)
            inputs = dict(
                samples=empty_latent, start_from="empty latent", checkpoint="ckpt.safetensors",
                prompt="hello", sampler="euler", steps=6, denoise=1.0, seed=66, vram_budget="auto",
                text_encoder="enc.safetensors", video_vae="minimax_h3_video_vae_int8_convrot.safetensors",
                audio_vae="aud.safetensors",
            )
            # Submission 1: user only consumes slot 0 (video_latent).
            first_out = run_with_comfy_cache(key, lambda: sampler_node.TelaFL2VASampler.execute(**inputs))
            _ = first_out.args[0]

            # Submission 2: user connects slot 2 (images) to SaveVideo / PreviewImage with identical inputs (cache hit).
            second_out = run_with_comfy_cache(key, lambda: self.fail("Expected ComfyUI cache hit on identical inputs"))
            gen_mock.assert_called_once()
            self.assertEqual(gen_mock.call_args.kwargs["preview"], True)
            self.assertIs(gen_mock.call_args.kwargs["vae_tileshare"], False)
            self.assertEqual(tuple(second_out.args[2].shape), (39, 512, 320, 3))
            sampler_node.TelaFL2VASampler.execute(**inputs, vae_tileshare=True)
            self.assertIs(gen_mock.call_args.kwargs["vae_tileshare"], True)
            sampler_node.TelaFL2VASampler.execute(**inputs, force_single_pass=True)
            self.assertIs(gen_mock.call_args.kwargs["force_single_pass"], True)

    def test_input_latent_ignores_keep_audio_for_both_samplers(self):
        populated = {"samples": torch.ones((1, 24, 17, 20, 32))}
        keep_audio = {"waveform": torch.ones((1, 2, 90000)), "sample_rate": 32000}
        fake_vae = Mock()
        fake_vae.decode.return_value = torch.ones((56, 2, 2, 3))

        fake_audio_nodes = types.ModuleType("comfy_extras.nodes_audio")
        fake_audio_nodes.VAEEncodeAudio = types.SimpleNamespace(
            execute=Mock(return_value=types.SimpleNamespace(args=({"samples": torch.ones((1, 32, 2, 94))},)))
        )
        fake_audio_nodes.vae_decode_audio = Mock()

        for model_type in ("FL2VA", "Ref2VA"):
            for denoise in (0.0, 0.2):
                with (
                    self.subTest(model_type=model_type, denoise=denoise),
                    patch.dict(sys.modules, {"comfy_extras": types.ModuleType("comfy_extras"),
                                             "comfy_extras.nodes_audio": fake_audio_nodes}),
                    patch.object(sampler_node, "encode_conditions", return_value=([("cond", {})], Mock())),
                    patch.object(sampler_node, "load_vae", return_value=fake_vae),
                    patch.object(sampler_node, "refine_latent", return_value=populated) as refine_mock,
                ):
                    out = sampler_node.sample_h3(
                        samples=populated, start_from="input latent", model_type=model_type,
                        checkpoint="ckpt.safetensors", prompt="refine", sampler="euler",
                        steps=3, denoise=denoise, seed=77, vram_budget="auto",
                        source_audio=keep_audio, text_encoder="enc.safetensors",
                        video_vae="minimax_h3_video_vae_fp16.safetensors", audio_vae="aud.safetensors",
                    )
                    self.assertEqual(torch.count_nonzero(out.args[1]["waveform"]).item(), 0)
                    if denoise:
                        self.assertIsNone(refine_mock.call_args.args[1])
                    else:
                        refine_mock.assert_not_called()
        fake_audio_nodes.VAEEncodeAudio.execute.assert_not_called()

    def test_refinement_keeps_encoder_alive_for_subprocess_vram_cleanup(self):
        latent = {"samples": torch.ones((1, 24, 17, 20, 32))}
        encoder_refs = []

        def encode_conditions(*args, **kwargs):
            encoder = Mock()
            encoder_refs.append(weakref.ref(encoder))
            return [], encoder

        def refine_latent(*args, **kwargs):
            self.assertIsNotNone(encoder_refs[0]())
            return latent

        with (
            patch.object(sampler_node, "encode_conditions", side_effect=encode_conditions),
            patch.object(sampler_node, "refine_latent", side_effect=refine_latent),
            patch.object(sampler_node, "sampler_outputs", return_value=latent),
        ):
            sampler_node.sample_h3(
                samples=latent, start_from="input latent", model_type="FL2VA",
                checkpoint="ckpt.safetensors", prompt="refine", sampler="euler",
                steps=3, denoise=0.2, seed=77, vram_budget="auto",
                text_encoder="enc.safetensors", video_vae="video.safetensors", audio_vae="audio.safetensors",
            )
        self.assertIsNone(encoder_refs[0]())

    def test_latent_and_refine_nodes_retain_logs_while_deleting_large_tensors(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            fake_exe = root / "runtime" / "bin" / "tela.exe"
            fake_exe.parent.mkdir(parents=True)
            fake_exe.write_bytes(b"exe")
            if sys.platform == "win32":
                library = fake_exe.with_name("h3.dll")
            else:
                library = fake_exe.parent.parent / "lib" / "libh3.so"
                library.parent.mkdir()
            library.write_bytes(b"library")
            tok = root / "runtime" / "assets" / "qwen2-tokenizer"
            tok.mkdir(parents=True)
            (tok / "vocab.json").write_text("{}", encoding="utf-8")
            temp_dir = root / "temp"

            def fake_latent_process(cmd, output, *_args, **_kwargs):
                job = json.loads(pathlib.Path(cmd[2]).read_text(encoding="utf-8"))
                self.assertIs(job["vae_tileshare"], True)
                self.assertIs(job["force_single_pass"], True)
                self.assertEqual(job["shift"], "12/3")
                self.assertNotIn("live_preview", job)
                output.with_suffix(".log").write_text("stages sample_ms=12.3\n", encoding="utf-8")
                np.savez(
                    output,
                    latent=np.zeros((24, 12, 32, 20), dtype=np.float32),
                    audio=np.zeros((52000, 2), dtype=np.float32),
                    audio_rate=np.int64(32000),
                    frames=np.zeros((39, 512, 320, 3), dtype=np.uint8),
                )

            with patch.object(latent_node, "find_executable", return_value=fake_exe), \
                 patch.object(latent_node.folder_paths, "get_temp_directory", return_value=str(temp_dir)), \
                 patch.object(latent_node.folder_paths, "get_full_path_or_raise", return_value=str(fake_exe)), \
                 patch.object(latent_node, "resolve_weight", return_value=fake_exe), \
                 patch.object(latent_node, "run_output_process", side_effect=fake_latent_process):
                latent_node.generate_latent(
                    "ckpt.safetensors", "prompt", (320, 512, 39), 1, "auto", "euler", "1,0", (),
                    [], None, None, preview=True, vae_tileshare=True, force_single_pass=True,
                )
            logs = list(temp_dir.rglob("tela.log"))
            npz_files = list(temp_dir.rglob("*.npz"))
            self.assertEqual(len(logs), 1)
            self.assertEqual(npz_files, [])

            def fake_refine_process(_cmd, output, *_args, **_kwargs):
                self.assertEqual(_cmd[_cmd.index("--request") + 1], "request.safetensors")
                self.assertEqual(_kwargs["cwd"], output.parent)
                output.with_suffix(".log").write_text("stages sample_ms=5.0\n", encoding="utf-8")
                output.write_bytes(b"safetensors")

            with patch.object(refine_node, "find_executable", return_value=fake_exe), \
                 patch.object(refine_node, "find_h3_library", side_effect=FileNotFoundError), \
                 patch.object(refine_node.folder_paths, "get_temp_directory", return_value=str(temp_dir)), \
                 patch.object(refine_node.folder_paths, "get_full_path_or_raise", return_value=str(fake_exe)), \
                 patch.object(refine_node, "build_request", return_value={}), \
                 patch.object(refine_node, "save_file", side_effect=lambda _d, p: pathlib.Path(p).write_bytes(b"req")), \
                 patch.object(refine_node, "run_output_process", side_effect=fake_refine_process), \
                 patch.object(refine_node, "load_file", return_value={"video": torch.zeros((24, 12, 32, 20))}):
                refine_node.refine_latent(
                    torch.zeros((1, 24, 12, 32, 20)), None, [], "ckpt.safetensors", (), "euler", torch.tensor([0.2, 0.0]), 1, "auto",
                )
            refine_logs = list(temp_dir.rglob("refined.log"))
            st_files = list(temp_dir.rglob("*.safetensors"))
            self.assertEqual(len(refine_logs), 1)
            self.assertEqual(st_files, [])

    def test_refinement_cleanup_does_not_hide_results_or_render_errors(self):
        video = torch.zeros((1, 24, 2, 4, 4))
        loaded = torch.ones_like(video[0])
        original_unlink = pathlib.Path.unlink
        for error in (None, RuntimeError("Tela render failed")):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as directory:
                work = pathlib.Path(directory)
                request = work / "request.safetensors"
                output = work / "refined.safetensors"
                request.write_bytes(b"request")
                output.write_bytes(b"result")
                requests = []

                def unlink(path, *, missing_ok=False):
                    if path == request:
                        requests.append(path)
                        if len(requests) > 1:
                            return original_unlink(path, missing_ok=missing_ok)
                    locked = PermissionError("File held by another process")
                    locked.winerror = 32
                    raise locked

                with (
                    patch.object(refine_node, "find_executable", return_value=work / "tela.exe"),
                    patch.object(refine_node, "allocate_comfy_task_directory", return_value=work),
                    patch.object(refine_node, "build_request", return_value={}),
                    patch.object(refine_node, "save_file"),
                    patch.object(refine_node, "run_output_process", side_effect=error),
                    patch.object(refine_node, "load_file", return_value={"video": loaded}),
                    patch.object(refine_node, "sleep", create=True),
                    patch.object(pathlib.Path, "unlink", unlink),
                    self.assertLogs(refine_node.__name__, level="WARNING") as logs,
                ):
                    args = (video, None, [], "h3.safetensors", (), "euler", torch.tensor([0.2, 0.0]), 1, "auto")
                    if error is None:
                        result = refine_node.refine_latent(*args)["samples"]
                        torch.testing.assert_close(result, loaded.unsqueeze(0))
                        if sys.platform == "win32":
                            self.assertNotEqual(result.data_ptr(), loaded.data_ptr())
                    else:
                        with self.assertRaisesRegex(RuntimeError, "Tela render failed"):
                            refine_node.refine_latent(*args)
                self.assertFalse(request.exists())
                self.assertTrue(output.exists())
                self.assertIn(str(output), logs.output[0])


if __name__ == "__main__":
    unittest.main()
