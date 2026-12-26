"""Tela Tuning Settings: the controls, the Tela options they send and Tela's own errors."""
from contextlib import contextmanager
import json
import pathlib
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

from _comfy_stubs import load_plugin_module

backend = load_plugin_module("backend")
latent_worker = load_plugin_module("latent_worker")
latent_node = load_plugin_module("latent_node")
sampler_node = load_plugin_module("sampler_node")
tuning = load_plugin_module("runtime_tuning")
v2 = load_plugin_module("sampler_v2")
tuning_node = load_plugin_module("tuning_node")
media = load_plugin_module("cli_media")
refine_node = load_plugin_module("refine_node")

TUNING_IDS = ["cuda_graph", "qkv_chunk", "spark_tuning", "reuse", "attention_precision", "decoder_precision",
              "text_quant", "ref_tokens", "ref_cache"]


@contextmanager
def selected_runtime(version, abi=5):
    """The runtime the version gate sees. The identity mock tells whether it was read."""
    with (patch.object(tuning, "find_executable", return_value=pathlib.Path(__file__)),
          patch.object(tuning, "manual_runtime_identity", return_value=(version, abi)) as identity):
        yield identity


def ref_lora():
    return backend.LoRA(pathlib.Path("codecopsd_minimax_h3_ref2va.safetensors"), 1.0, "ref")


class TuningSettingsNodeTest(unittest.TestCase):
    def test_controls_are_optional_and_default_to_not_sent(self):
        schema = tuning_node.TelaTuningSettings.define_schema()
        self.assertEqual((schema.node_id, schema.category), ("MieTelaTuningSettings", v2.SETTINGS))
        inputs = schema.inputs
        self.assertEqual([i["id"] for i in inputs], [*TUNING_IDS, "options"])
        by_id = {i["id"]: i for i in inputs}
        for name in ("cuda_graph", "attention_precision", "decoder_precision", "text_quant", "ref_cache"):
            with self.subTest(name=name):
                field = by_id[name]
                self.assertEqual(field["default"], "default")
                self.assertEqual(field["options"][0], "default")
                self.assertTrue(field["optional"])
        for name, modes in (("qkv_chunk", ["default", "auto", "off", "Custom"]), ("spark_tuning", ["default", "Custom"]),
                            ("reuse", ["default", "on", "off"]), ("ref_tokens", ["default", "full", "codec", "pcrg"])):
            with self.subTest(name=name):
                field = by_id[name]
                self.assertTrue(field["optional"])
                self.assertEqual([option["name"] for option in field["options"]], modes)
                self.assertEqual(field["options"][0]["inputs"], [])
        children = {option["name"]: [i["id"] for i in option["inputs"]] for option in by_id["reuse"]["options"]}
        self.assertEqual(children["on"], ["blocks", "anchor", "schedule"])
        spark = by_id["spark_tuning"]["options"][1]["inputs"]
        self.assertEqual([(i["id"], i["default"]) for i in spark], [("topk", 0.2), ("warmup", 0.2), ("min_rows", 12288)])
        rows = by_id["qkv_chunk"]["options"][3]["inputs"][0]
        self.assertEqual((rows["id"], rows["min"], rows["step"], rows["default"]), ("rows", 64, 64, 4096))
        codec, pcrg = by_id["ref_tokens"]["options"][2:]
        self.assertEqual([i["id"] for i in codec["inputs"]], ["codec_drop"])
        self.assertEqual([(i["id"], i["default"]) for i in pcrg["inputs"]], [("pcrg_drop", 0.7), ("pcrg_sigma", 0.4)])
        self.assertEqual(by_id["attention_precision"]["options"], ["default", "fp8", "int8", "fp4"])
        self.assertEqual(by_id["decoder_precision"]["options"], ["default", "int8", "int8:bf16", "int4", "fp16"])
        self.assertEqual(by_id["text_quant"]["options"],
                         ["default", "auto", "int8", "int4", "w4a8", "w4a16", "nvfp4", "nvfp4a8", "bf16"])
        self.assertEqual(by_id["ref_cache"]["options"], ["default", "off", "auto", "dna"])

    def test_execute_resolves_the_dynamic_combos_and_rejects_bad_values(self):
        run = tuning_node.TelaTuningSettings.execute
        # Absent controls stay absent, and the node keeps the settings chained into it.
        self.assertEqual(run().args[0], {})
        self.assertEqual(run(options={"vram_budget": "8gb"}, cuda_graph="on").args[0],
                         {"vram_budget": "8gb", "cuda_graph": "on"})
        opts = run(cuda_graph="default", qkv_chunk={"qkv_chunk": "default", "rows": 4096},
                   spark_tuning={"spark_tuning": "default", "topk": 0.2, "warmup": 0.2, "min_rows": 12288},
                   reuse={"reuse": "default", "blocks": 0, "anchor": 0, "schedule": "default"},
                   attention_precision="default", decoder_precision="default", text_quant="default",
                   ref_tokens={"ref_tokens": "default", "codec_drop": 0.7}, ref_cache="default").args[0]
        self.assertEqual(opts, dict(cuda_graph="default", qkv_chunk="default", spark_tuning=None, reuse=None,
                                    attention_precision="default", decoder_precision="default", text_quant="default",
                                    ref_tokens=None, ref_cache="default"))
        opts = run(cuda_graph="on", qkv_chunk={"qkv_chunk": "Custom", "rows": 2048},
                   spark_tuning={"spark_tuning": "Custom", "topk": 0.15, "warmup": 0.0, "min_rows": 0},
                   reuse={"reuse": "on", "blocks": 20, "anchor": 2, "schedule": "flat"},
                   attention_precision="fp8", decoder_precision="int4", text_quant="w4a16",
                   ref_tokens={"ref_tokens": "pcrg", "pcrg_drop": 0.6, "pcrg_sigma": 0.3}, ref_cache="auto").args[0]
        self.assertEqual(opts, dict(cuda_graph="on", qkv_chunk=2048, spark_tuning={"topk": 0.15, "warmup": 0.0, "min_rows": 0},
                                    reuse={"mode": "on", "blocks": 20, "anchor": 2, "schedule": "flat"},
                                    attention_precision="fp8", decoder_precision="int4", text_quant="w4a16",
                                    ref_tokens={"mode": "pcrg", "drop": 0.6, "sigma": 0.3}, ref_cache="auto"))
        self.assertEqual(run(qkv_chunk={"qkv_chunk": "off"}, reuse={"reuse": "off"},
                             ref_tokens={"ref_tokens": "codec", "codec_drop": 0.5}).args[0],
                         dict(qkv_chunk="off", reuse={"mode": "off"}, ref_tokens={"mode": "codec", "drop": 0.5}))
        self.assertEqual(run(reuse={"reuse": "on", "blocks": 10, "anchor": 0, "schedule": "adaptive"}).args[0],
                         dict(reuse={"mode": "on", "blocks": 10, "anchor": 0, "schedule": "adaptive"}))
        for invalid, message in (
            (dict(cuda_graph="maybe"), "CUDA Graph must be one of"),
            (dict(qkv_chunk="Custom"), "Rows must be an integer, got None"),
            (dict(qkv_chunk={"qkv_chunk": "Custom", "rows": 4096.0}), "Rows must be an integer, got 4096.0"),
            (dict(spark_tuning={"spark_tuning": "Custom", "topk": "0.3"}), "Top-K must be a number, got '0.3'"),
            (dict(spark_tuning={"spark_tuning": "Custom", "min_rows": 0.5}), "Min Rows must be an integer, got 0.5"),
            (dict(spark_tuning="on"), "Spark Tuning must be one of default, Custom"),
            (dict(reuse={"reuse": "on", "anchor": 1.5}), "Anchor Step must be an integer, got 1.5"),
            (dict(reuse={"reuse": "on", "schedule": "linear"}), "Reuse Schedule must be one of"),
            (dict(reuse={"reuse": "sometimes"}), "Block Reuse must be one of"),
            (dict(attention_precision="bf16"), "Attention Precision must be one of"),
            (dict(decoder_precision="int2"), "Video Decoder Precision must be one of"),
            (dict(text_quant="fp8"), "Text Encoder Precision must be one of"),
            (dict(ref_tokens={"ref_tokens": "pcrg", "pcrg_sigma": True}), "Sigma must be a number, got True"),
            (dict(ref_cache="dna:0,3"), "Reference Cache must be one of"),
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, message):
                run(**invalid)

    def test_numbers_that_only_tela_can_judge_go_out_as_set(self):
        """ComfyUI holds typed values to the widget limits. A linked value reaches Tela, which names its own limit."""
        values = tuning.tuning_values(dict(
            qkv_chunk={"qkv_chunk": "Custom", "rows": 100}, reuse={"reuse": "on", "blocks": 51},
            spark_tuning={"spark_tuning": "Custom", "topk": 1.5}, ref_tokens={"ref_tokens": "codec", "codec_drop": 1.0}))
        options = tuning.tuning_options(qkv_chunk=values["qkv_chunk"], reuse=values["reuse"], spark_tuning=values["spark_tuning"])
        self.assertEqual((options["qkv-chunk"], options["reuse-blocks"], options["spark-topk"]), ("100", "51", "1.5"))
        self.assertEqual(tuning.reference_token_options(values["ref_tokens"]), {"ref-tokens": "codec:1"})


class TuningOptionsTest(unittest.TestCase):
    def test_defaults_send_nothing_and_each_control_maps_to_its_tela_option(self):
        with selected_runtime("0.5.25") as identity:
            self.assertEqual(tuning.tuning_options(), {})
            self.assertEqual(tuning.reference_token_options(), {})
            identity.assert_not_called()
            options = tuning.tuning_options(
                cuda_graph="off", qkv_chunk=2048, spark_tuning={"topk": 0.15, "warmup": 0.0, "min_rows": 0},
                reuse={"mode": "on", "blocks": 20, "anchor": 2, "schedule": "flat"},
                attention_precision="fp8", decoder_precision="int4", text_quant="w4a16")
            self.assertEqual(options, {
                "cuda-graph": "off", "qkv-chunk": "2048", "spark-topk": "0.15", "spark-warmup": "0", "spark-min-rows": "0",
                "reuse": "on", "reuse-blocks": "20", "reuse-anchor": "2", "reuse-schedule": "flat",
                "quant": ["attn=fp8", "vae-video-dec=int4", "text=w4a16"],
            })
            self.assertEqual(list(options)[5:9], ["reuse", "reuse-blocks", "reuse-anchor", "reuse-schedule"])
            self.assertEqual(list(latent_worker.option_items(options))[-3:],
                             [("quant", "attn=fp8"), ("quant", "vae-video-dec=int4"), ("quant", "text=w4a16")])
            for reuse, expected in (
                (dict(mode="off"), {"reuse": "off"}),
                (dict(mode="on", blocks=0, anchor=0, schedule="default"), {"reuse": "on"}),
                (dict(mode="on", blocks=10, anchor=0, schedule="adaptive"),
                 {"reuse": "on", "reuse-blocks": "10", "reuse-schedule": "adaptive"}),
            ):
                with self.subTest(reuse=reuse):
                    self.assertEqual(tuning.tuning_options(reuse=reuse), expected)
            # Custom sends all three values, also where they equal Tela's defaults.
            self.assertEqual(tuning.tuning_options(spark_tuning=dict(tuning.SPARK_DEFAULTS)),
                             {"spark-topk": "0.2", "spark-warmup": "0.2", "spark-min-rows": "12288"})
            for tokens, cache, expected in (
                ({"mode": "full"}, "default", {"ref-tokens": "full"}),
                ({"mode": "codec", "drop": 0.5}, "off", {"ref-tokens": "codec:0.5", "ref-cache": "off"}),
                ({"mode": "pcrg", "drop": 0.6, "sigma": 0.3}, "auto", {"ref-tokens": "pcrg:0.6:0.3", "ref-cache": "auto"}),
                (None, "dna", {"ref-cache": "dna"}),
            ):
                with self.subTest(tokens=tokens, cache=cache):
                    self.assertEqual(tuning.reference_token_options(tokens, cache), expected)

    def test_only_a_decoder_precision_reads_the_runtime(self):
        """Before ABI 5 it would replace the selected Video VAE. Tela answers for every other value itself."""
        for precision in tuning.DECODER_PRECISIONS[1:]:
            with self.subTest(precision=precision):
                for version, abi in (("0.4.8", 2), ("0.5.1", 4)):
                    with selected_runtime(version, abi), self.assertRaisesRegex(
                            ValueError, "^Video Decoder Precision requires Tela v0.5.8 or newer. Open Tela Check"):
                        tuning.tuning_options(decoder_precision=precision)
                for version in ("0.5.8", "0.5.25", "0.5.26"):
                    with selected_runtime(version):
                        self.assertEqual(tuning.tuning_options(decoder_precision=precision),
                                         {"quant": [f"vae-video-dec={precision}"]})
        with selected_runtime("0.4.8", 2) as identity:
            self.assertEqual(tuning.tuning_options(attention_precision="fp4", text_quant="w4a16"),
                             {"quant": ["attn=fp4", "text=w4a16"]})
            self.assertEqual(tuning.reference_token_options(ref_cache="dna"), {"ref-cache": "dna"})
            identity.assert_not_called()


class TuningInSamplersTest(unittest.TestCase):
    def setUp(self):
        self.settings = dict(samples={"samples": torch.zeros(1, 24, 22, 2, 4)}, start_from="empty latent",
                             model_type="Ref2VA", checkpoint="base", prompt="test", sampler="euler", steps=4, denoise=1.,
                             seed=1, text_encoder="text", video_vae="video", audio_vae="audio", reference_image=object())

    def test_generation_forwards_the_options_with_the_host_options(self):
        with (patch.object(sampler_node, "generate_latent", return_value=({}, {}, None)) as render,
              patch.object(sampler_node, "sampler_outputs"), selected_runtime("0.5.25") as identity):
            sampler_node.sample_h3(**self.settings)
            self.assertEqual(render.call_args.kwargs["host_options"], {})
            # A :ref LoRA alone changes nothing: Reference Tokens decides.
            sampler_node.sample_h3(**self.settings, lora_stack=(ref_lora(),))
            self.assertEqual(render.call_args.kwargs["host_options"], {})
            identity.assert_not_called()
            sampler_node.sample_h3(**self.settings, step_cache="reuse", cuda_graph="on", qkv_chunk=2048,
                                   reuse={"mode": "on", "blocks": 20, "anchor": 0, "schedule": "default"},
                                   attention_precision="fp4", decoder_precision="int8:bf16", text_quant="int8",
                                   ref_tokens={"mode": "pcrg", "drop": 0.6, "sigma": 0.3}, ref_cache="auto")
            self.assertEqual(list(render.call_args.kwargs["host_options"].items()), [
                ("step-cache", "reuse"), ("cuda-graph", "on"), ("qkv-chunk", "2048"), ("reuse", "on"), ("reuse-blocks", "20"),
                ("quant", ["attn=fp4", "vae-video-dec=int8:bf16", "text=int8"]),
                ("ref-tokens", "pcrg:0.6:0.3"), ("ref-cache", "auto")])

    def test_tela_checks_the_gpu_the_lora_and_the_windows_itself(self):
        """What the plugin cannot judge reaches Tela unchanged, and Tela's own error reaches the user."""
        error = RuntimeError("original Tela diagnostic")
        jobs = []

        def render(_executable, _library, config, *_args, **_kwargs):
            jobs.append(json.loads(config.read_text(encoding="utf-8")))
            raise error

        video = types.SimpleNamespace(get_components=lambda: types.SimpleNamespace(
            images=torch.zeros(5, 16, 16, 3), frame_rate=24, audio=None))
        guide = dict(self.settings, samples={"samples": torch.zeros(1, 24, 72, 2, 4)}, reference_video=video,
                     reference_image=torch.zeros(1, 16, 16, 3), window_settings={"window_frames": 124, "window_overlap": 22})
        with tempfile.TemporaryDirectory() as temp:
            exe = pathlib.Path(temp) / "bin" / "tela"
            tokenizer = pathlib.Path(temp) / "assets" / "qwen2-tokenizer"
            tokenizer.mkdir(parents=True)
            (tokenizer / "vocab.json").write_text("{}", encoding="utf-8")
            with (patch.object(latent_node, "find_executable", return_value=exe),
                  patch.object(latent_node, "find_h3_library", return_value=exe),
                  patch.object(latent_node.folder_paths, "get_temp_directory", return_value=temp),
                  patch.object(latent_node.folder_paths, "get_full_path_or_raise", return_value=str(exe)),
                  patch.object(latent_node, "resolve_weight", return_value=exe),
                  patch.object(latent_node, "try_resident_task", side_effect=render) as resident,
                  patch.object(latent_node, "run_output_process") as retry):
                for settings, expected in (
                    (dict(ref_tokens={"mode": "codec", "drop": 0.7}), {"ref-tokens=codec:0.7", "window-frames=124"}),
                    (dict(ref_tokens={"mode": "pcrg", "drop": 0.7, "sigma": 0.4}),
                     {"ref-tokens=pcrg:0.7:0.4", "window-frames=124"}),
                    (dict(attention_precision="fp4"), {"quant=attn=fp4"}),
                ):
                    for version in ("0.5.25", "0.5.26"):
                        with self.subTest(settings=settings, version=version), selected_runtime(version):
                            resident.reset_mock()
                            with self.assertRaises(RuntimeError) as caught:
                                sampler_node.sample_h3(**guide, **settings)
                            self.assertIs(caught.exception, error)
                            resident.assert_called_once()
                            self.assertLessEqual(expected, set(latent_worker.generation_options(jobs.pop(), 5)))
                retry.assert_not_called()

    def test_replay_carries_the_plan_options_and_the_cache_but_not_reference_tokens(self):
        latent = dict(self.settings, samples={"samples": torch.ones(1, 24, 22, 2, 4)}, start_from="input latent",
                      denoise=0.5)
        with (patch.object(sampler_node, "encode_conditions", return_value=([], None)),
              patch.object(sampler_node, "generate_latent") as generate,
              patch.object(sampler_node, "refine_latent", return_value={}) as refine,
              patch.object(sampler_node, "sampler_outputs")):
            with self.assertLogs(sampler_node.logger, level="INFO") as logs:
                sampler_node.sample_h3(**latent, cuda_graph="auto", attention_precision="fp8",
                                       ref_tokens={"mode": "full"}, ref_cache="auto")
            self.assertEqual(refine.call_args.kwargs["host_options"],
                             {"cuda-graph": "auto", "quant": ["attn=fp8"], "ref-cache": "auto"})
            self.assertTrue(any("Reference Tokens apply to first-pass generation" in line for line in logs.output))
            generate.assert_not_called()

    def test_v2_sampler_passes_the_chain_through(self):
        settings = tuning_node.TelaTuningSettings.execute(cuda_graph="on", ref_tokens={"ref_tokens": "full"}).args[0]
        model = v2.TelaH3Models.execute("base", "text", "video", "audio").args[0]
        with patch.object(v2, "sample_h3") as sample:
            v2.TelaFL2VASamplerV2.execute(model, "prompt", {"samples": torch.zeros(1, 24, 22, 2, 4)}, options=settings,
                                         seed=1)
        self.assertEqual(sample.call_args.kwargs["cuda_graph"], "on")
        self.assertEqual(sample.call_args.kwargs["ref_tokens"], {"mode": "full"})


class TuningInWorkerAndReplayTest(unittest.TestCase):
    def test_the_worker_emits_the_decoder_precision_after_the_decoder_file(self):
        job = dict(checkpoint="h3", text_encoder="text", video_vae="F:/video.safetensors", audio_vae="audio",
                   tokenizer="tok", vram_budget="auto", sampler="euler", knots="1,0", loras=[],
                   host_options={"cuda-graph": "on", "quant": ["attn=fp8", "vae-video-dec=int4", "text=int8"],
                                 "ref-tokens": "codec:0.7", "ref-cache": "auto"})
        options = latent_worker.generation_options(job, 5)
        sampler = options.index("sampler=euler")
        self.assertLess(options.index("video-vae-decode=F:/video.safetensors"), sampler)
        self.assertEqual(options[sampler + 1:sampler + 8],
                         ["cuda-graph=on", "quant=attn=fp8", "quant=vae-video-dec=int4", "quant=text=int8",
                          "ref-tokens=codec:0.7", "ref-cache=auto", "steps=1"])
        self.assertEqual(latent_worker.generation_options(dict(job, host_options={}), 5),
                         options[:sampler + 1] + options[sampler + 7:])

    def test_replay_request_repeats_quant_on_the_cli_and_the_worker(self):
        video = torch.zeros((1, 24, 12, 2, 2))
        host = {"cuda-graph": "on", "quant": ["attn=fp8", "text=int8"]}
        with tempfile.TemporaryDirectory() as tmp:
            work = pathlib.Path(tmp) / "task"
            work.mkdir()
            exe = pathlib.Path(tmp) / "tela.exe"
            exe.write_bytes(b"")
            with (patch.object(refine_node, "find_executable", return_value=exe),
                  patch.object(refine_node, "find_h3_library", side_effect=FileNotFoundError),
                  patch.object(refine_node.folder_paths, "get_full_path_or_raise", return_value=str(exe)),
                  patch.object(refine_node, "allocate_comfy_task_directory", return_value=work),
                  patch.object(refine_node, "prepare_vram_for_subprocess"),
                  patch.object(refine_node, "run_output_process") as run,
                  patch.object(refine_node, "save_file"),
                  patch.object(refine_node, "load_file", side_effect=lambda _path: {"video": video[0]})):
                refine_node._replay_request({}, video, None, "base", (), "euler", "auto", None, refine_node.AUTOMATIC, 0,
                                            host_options=host)
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--cuda-graph") + 1], "on")
            self.assertEqual([command[i + 1] for i, flag in enumerate(command) if flag == "--quant"], ["attn=fp8", "text=int8"])
            # Native replay: the worker's replay.json carries the same repeated quant entries.
            captured = {}

            def resident(_executable, _library, config, _output, *_args, **_kwargs):
                captured["config"] = json.loads(config.read_text(encoding="utf-8"))
                return True

            with (patch.object(refine_node, "find_executable", return_value=exe),
                  patch.object(refine_node, "find_h3_library", return_value=exe.with_name("h3.dll")),
                  patch.object(refine_node, "manual_runtime_identity", return_value=("0.5.26", 5)),
                  patch.object(refine_node.folder_paths, "get_full_path_or_raise", return_value=str(exe)),
                  patch.object(refine_node, "allocate_comfy_task_directory", return_value=work),
                  patch.object(refine_node, "try_resident_task", side_effect=resident) as resident_task,
                  patch.object(refine_node, "run_output_process") as run,
                  patch.object(refine_node, "save_file"),
                  patch.object(refine_node, "load_file", side_effect=lambda _path: {"video": video[0]})):
                refine_node._replay_request({}, video, None, "base", (), "euler", "auto", None, refine_node.AUTOMATIC, 0,
                                            host_options=host)
            resident_task.assert_called_once()
            run.assert_not_called()
            options = captured["config"]["options"]
            self.assertIn("cuda-graph=on", options)
            self.assertEqual([option for option in options if option.startswith("quant=")], ["quant=attn=fp8", "quant=text=int8"])
            self.assertEqual(captured["config"]["library"], str(exe.with_name("h3.dll")))


class TuningOnCliNodesTest(unittest.TestCase):
    def test_every_cli_render_passes_the_options(self):
        # Ideogram and the pixel upscalers send them as well. Tela names the ones their model does not take.
        settings = tuning_node.TelaTuningSettings.execute(
            cuda_graph="on", attention_precision="fp8", text_quant="int8", qkv_chunk={"qkv_chunk": "auto"},
            ref_tokens={"ref_tokens": "codec", "codec_drop": 0.6}, ref_cache="auto").args[0]
        for h3 in (True, False):
            with self.subTest(h3=h3), selected_runtime("0.5.25"):
                self.assertEqual(media.runtime_args(settings, h3=h3),
                                 ["--cuda-graph", "on", "--qkv-chunk", "auto", "--quant", "attn=fp8", "--quant",
                                  "text=int8", "--ref-tokens", "codec:0.6", "--ref-cache", "auto"])
        # A GUI chain carries all nine controls.
        untouched = dict(cuda_graph="default", qkv_chunk={"qkv_chunk": "default", "rows": 4096},
                         spark_tuning={"spark_tuning": "default"}, reuse={"reuse": "default"},
                         attention_precision="default", decoder_precision="default", text_quant="default",
                         ref_tokens={"ref_tokens": "default"}, ref_cache="default")
        defaults = tuning_node.TelaTuningSettings.execute(**untouched).args[0]
        self.assertEqual(set(defaults), set(TUNING_IDS))
        for h3 in (True, False):
            self.assertEqual(media.runtime_args(defaults, h3=h3), [])
        with selected_runtime("0.5.1", 4), self.assertRaisesRegex(ValueError, "Video Decoder Precision requires Tela v0.5.8"):
            media.runtime_args(dict(decoder_precision="fp16"), h3=True)

    def test_a_cli_render_keeps_telas_error(self):
        error = RuntimeError("original Tela diagnostic")
        with (tempfile.TemporaryDirectory() as folder, selected_runtime("0.5.25"),
              patch.object(media, "find_executable", return_value=pathlib.Path(__file__)),
              patch.object(media, "tela_subprocess_env", return_value={}),
              patch.object(media, "prepare_vram_for_subprocess"),
              patch.object(media, "run_output_process", side_effect=error) as run):
            with self.assertRaises(RuntimeError) as caught:
                media.run_cli(pathlib.Path(folder), media.runtime_args(dict(attention_precision="fp4"), h3=True), "out.mp4")
            self.assertIs(caught.exception, error)
            run.assert_called_once()
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--quant") + 1], "attn=fp4")

    def test_viggle_remake_and_refvsr_video_forward_the_options_like_h3_image(self):
        install = load_plugin_module("install")
        media_v2, viggle, ref = (load_plugin_module(name) for name in ("media_v2", "viggle_node", "refvsr_node"))
        runtime = tuning_node.TelaTuningSettings.execute(cuda_graph="on", text_quant="int8", attention_precision="int8").args[0]
        expected = ["--cuda-graph", "on", "--quant", "attn=int8", "--quant", "text=int8"]
        with tempfile.TemporaryDirectory() as folder:
            task = pathlib.Path(folder)
            options = media_v2.TelaViggleOptions.execute(checkpoint="c", text_encoder="te", video_vae="v", audio_vae="a",
                                                         task_type="swap", pins="", knots="", options=runtime).args[0]
            with (patch.object(viggle, "allocate_comfy_task_directory", return_value=task),
                  patch.object(viggle, "upright_video_source", return_value="source.mp4"),
                  patch.object(viggle, "video_output"), patch.object(viggle, "run_cli") as run):
                media_v2.TelaViggleRemakeV2.execute(options, video=object(), size="320x192", frames=22, prompt="swap",
                                                    seed=42)
            args = run.call_args.args[1]
            self.assertEqual([arg for pair in zip(args, args[1:]) if pair[0] in ("--cuda-graph", "--quant") for arg in pair],
                             expected)
            model = dict(checkpoint="ckpt", video_vae="vae", text_encoder="enc", audio_vae="avae")
            settings = ref.TelaRefVSRSettings.execute("up.safetensors", 2., .5, 2, options=runtime, refine_sampler="lcm").args[0]
            with (patch.object(ref, "find_executable", return_value=pathlib.Path(__file__)),
                  patch.object(ref, "executable_features", return_value=install.runtime_features("0.5.26", 5)),
                  patch.object(ref, "allocate_comfy_task_directory", return_value=task),
                  patch.object(ref, "upright_video_source", return_value=task / "source.mp4"),
                  patch.object(ref, "video_output", side_effect=lambda path: path),
                  patch.object(ref, "run_cli", return_value=task / "refvsr.mp4") as run):
                ref.TelaRefVSRVideo.execute(model, settings, object(), "prompt", 7)
            args = run.call_args.args[1]
            self.assertEqual([arg for pair in zip(args, args[1:]) if pair[0] in ("--cuda-graph", "--quant") for arg in pair],
                             expected)


if __name__ == "__main__":
    unittest.main()
