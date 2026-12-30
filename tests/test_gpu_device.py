import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from _comfy_stubs import load_plugin_module


gpu = load_plugin_module("gpu_device")
media = load_plugin_module("cli_media")
v2 = load_plugin_module("sampler_v2")
worker = load_plugin_module("latent_worker")


class DeviceRoutingTest(unittest.TestCase):
    def setUp(self):
        from comfy import model_management
        self.manager = model_management
        devices = patch.object(gpu, "visible_cuda_count", return_value=2)
        devices.start()
        self.addCleanup(devices.stop)

    def test_stable_index_and_follow_overrides_previous_settings(self):
        schema = v2.TelaRuntimeSettingsV2.define_schema()
        field = next(x for x in schema.inputs if x["id"] == "gpu_device")
        self.assertEqual(field["options"], [gpu.FOLLOW, "cuda:0", "cuda:1"])
        self.assertTrue(field["optional"] and field["advanced"] and field["socketless"])
        first = v2.TelaRuntimeSettingsV2.execute(gpu_device="cuda:1").args[0]
        self.assertEqual(first["gpu_device"], "cuda:1")
        follow = v2.TelaRuntimeSettingsV2.execute(options=first, gpu_device=gpu.FOLLOW).args[0]
        self.assertEqual(follow["gpu_device"], gpu.FOLLOW)

    def test_visible_ordinals_are_not_physical_indices(self):
        with (patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,2"),
              patch.object(self.manager, "get_torch_device", return_value=torch.device("cuda:1"))):
            for value, index in ((None, 1), (gpu.FOLLOW, 1), ("cuda:0", 0), ("cuda:1", 1)):
                handoff = gpu.device_handoff(value)
                self.assertEqual(handoff["device"], torch.device("cuda", index))
                self.assertEqual(worker.device_options(gpu.native_device(handoff), []), [f"device={index}"])
                self.assertEqual(gpu.cli_device(handoff), ["--device", str(index)])
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3,2")
        for value in ("cuda:2", "cuda:-1", "cuda", "", 1, False):
            with self.assertRaisesRegex(ValueError, "GPU Device"):
                gpu.device_handoff(value)

    def test_cpu_fallback_and_no_silent_downgrade(self):
        with (patch.object(gpu, "visible_cuda_count", return_value=0),
              patch.object(self.manager, "get_torch_device", return_value=torch.device("cpu"))):
            self.assertEqual(gpu.device_handoff(), {})
            with self.assertRaises(ValueError):
                gpu.device_handoff("cuda:0")

    def test_cli_passes_same_target_to_memory_and_render(self):
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(self.manager, "get_torch_device", return_value=torch.device("cuda:0")),
              patch.object(media, "find_executable", return_value=Path("tela")),
              patch.object(media, "metadata_arguments", return_value=[]),
              patch.object(media, "tela_subprocess_env", return_value={}),
              patch.object(media, "prepare_vram_for_subprocess") as prepare,
              patch.object(media, "run_output_process") as run):
            settings = dict(gpu_device="cuda:1", keep_comfy_models=True)
            media.run_cli(Path(tmp), ["--model", "a"], "clip.mp4", **media.cli_handoff(settings, "8gb"))
            prepare.assert_called_once_with(self.manager, device=torch.device("cuda:1"),
                                            vram_budget="8gb", keep_comfy_models=True)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd.count("--device"), 1)
            self.assertEqual(cmd[cmd.index("--device") + 1], "1")

    def test_resident_reuses_only_target_device_worker(self):
        residency = load_plugin_module("residency")
        backend = load_plugin_module("backend")
        manager = Mock()
        a, b = torch.device("cuda:0"), torch.device("cuda:1")
        manager.get_torch_device.return_value = a
        first, second = Mock(), Mock()
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(residency, "_memory_hook_active", True),
              patch.object(residency, "_workers", {a: first, b: second}),
              patch.object(backend, "manual_runtime_identity", return_value=("0.6.1", 5)),
              patch.object(backend, "tela_subprocess_env", return_value={}),
              patch.object(backend, "prepare_vram_for_subprocess") as prepare):
            path = Path(tmp) / "tela"
            path.touch()
            for _ in range(2):
                self.assertTrue(residency.try_resident_task(path, path, "config", "output", manager, "video",
                                                            **gpu.device_handoff("cuda:1")))
                second.run.call_args.kwargs["prepare"]()
                self.assertEqual(prepare.call_args.kwargs["device"], b)
            self.assertEqual(second.run.call_count, 2)
            first.run.assert_not_called()
            residency.release_all_workers("global")
            first.request_stop.assert_called_once()
            second.request_stop.assert_called_once()

    def test_cli_pressure_reaches_only_its_idle_worker_even_without_comfy_models(self):
        residency = load_plugin_module("residency")
        backend = load_plugin_module("backend")
        a, b = torch.device("cuda:0"), torch.device("cuda:1")
        first, second = Mock(), Mock()
        manager = Mock()
        manager.loaded_models.return_value = []
        manager.free_memory = lambda memory_required, device: None
        with (patch.object(residency, "_workers", {a: first, b: second}),
              patch.object(residency, "_memory_hook_active", False)):
            residency.install_memory_hook(manager)
            backend.prepare_vram_for_subprocess(manager, device=b)
            first.release_for_pressure.assert_not_called()
            second.release_for_pressure.assert_called_once()
            manager.unload_all_models.assert_not_called()
