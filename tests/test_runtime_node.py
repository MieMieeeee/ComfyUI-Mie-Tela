import importlib.util
import json
import ntpath
import os
import pathlib
import posixpath
import sys
import threading
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from _comfy_stubs import PACKAGE_NAME, install_comfy_stubs, load_plugin_module

install_comfy_stubs()
if "aiohttp" not in sys.modules:
    aiohttp = types.ModuleType("aiohttp")
    aiohttp.web = types.SimpleNamespace(StreamResponse=Mock)
    sys.modules["aiohttp"] = aiohttp


class RuntimeUpdateStreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_refmod_info_resolves_only_catalog_entries(self):
        runtime = load_plugin_module("runtime_node")
        ref = load_plugin_module("refmod_options")
        replay = load_plugin_module("refmod_replay")
        expected = dict(image=1, audio=1, video=0)
        with patch.object(ref, "filenames", return_value=["dir/白猫.safetensors"]), \
                patch.object(ref.folder_paths, "get_full_path_or_raise", return_value="cat.safetensors") as resolve, \
                patch.object(replay, "file_counts", return_value=expected) as counts:
            async def fetch(name):
                response = await runtime.refmod_info_endpoint(types.SimpleNamespace(query={"file": name}))
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                return json.loads(response.text)

            for name in ("none", None, "cat.safetensors", "../cat.safetensors", "/tmp/cat.safetensors"):
                self.assertIsNone(await fetch(name))
            resolve.assert_not_called()
            self.assertEqual(await fetch(r"dir\白猫.safetensors"), expected)
            resolve.assert_called_once_with("refmods", "dir/白猫.safetensors")
            counts.side_effect = ValueError("bad file")
            self.assertIsNone(await fetch("dir/白猫.safetensors"))

    async def test_build_choices_report_incompatible_driver_before_update(self):
        runtime_node = load_plugin_module("runtime_node")
        catalog = {"version": "v0.5.18", "older": [{"version": "v0.5.18", "cuda": "cu134"}]}
        app = web.Application()
        app.router.add_post("/runtime", runtime_node.check_runtime_endpoint)
        with (patch.object(runtime_node, "load_runtime_release", return_value=catalog),
              patch.object(runtime_node, "managed_runtime", return_value=None),
              patch.object(runtime_node, "detect_cuda_driver_version", return_value=12080)):
            async with TestClient(TestServer(app)) as client:
                response = await client.post("/runtime?action=builds")
                data = await response.json()
        self.assertEqual(data["driver_cuda"], "12.8")
        self.assertEqual(data["active_build"], "cu128")
        primary, alternate = data["choices"]
        self.assertTrue(primary["enabled"])
        self.assertFalse(alternate["enabled"])
        self.assertIn("CUDA 13.0", alternate["reason"])

    async def test_update_continues_after_disconnect_and_check_rejoins(self):
        runtime_node = load_plugin_module("runtime_node")
        release = threading.Event()

        def update(report, *, downloader):
            report({"event": "progress", "phase": "extract"})
            if not release.wait(4):
                raise RuntimeError("test waited too long for reconnect")
            report({"event": "progress", "phase": "verify"})
            return {"runtime_ready": True, "status": "Tela updated"}

        app = web.Application()
        app.router.add_post("/runtime", runtime_node.check_runtime_endpoint)
        with (patch.object(runtime_node, "UPDATE_HEARTBEAT", .01),
              patch.object(runtime_node, "update_runtime_status", side_effect=update) as operation,
              patch.object(runtime_node, "check_runtime_status", return_value={"runtime_ready": True, "status": "old version"})):
            async with TestClient(TestServer(app)) as client:
                first = await client.post("/runtime?action=update")
                try:
                    while (await first.content.readline()).find(b"extract") < 0:
                        if first.content.at_eof():
                            self.fail("update stream ended before extraction")
                    self.assertIn(b"heartbeat", await first.content.readline())
                    first.close()
                    second = await client.post("/runtime")
                    joined = await second.content.readline()
                    self.assertIn(b"extract", joined)
                    release.set()
                    self.assertIn("Tela updated", await second.text())
                    status = await client.post("/runtime?action=status")
                    self.assertIn("Tela updated", await status.text())
                    operation.assert_called_once()
                finally:
                    release.set()


class LifecycleTest(unittest.IsolatedAsyncioTestCase):
    async def test_free_preserves_accepted_responses_and_releases_only_on_request(self):
        residency = load_plugin_module("residency")
        app = web.Application()
        async def accepted(request):
            return web.Response(text="accepted")
        app.router.add_post("/free", accepted)
        app.router.add_post("/api/free", accepted)
        with patch.object(residency, "install_memory_hook"), patch.object(residency, "release_all_workers") as stop:
            residency.register_lifecycle(types.SimpleNamespace(app=app))
            async with TestClient(TestServer(app)) as client:
                for body in ("", "invalid", "[]", "null", "{}", '{"free_memory":false}'):
                    response = await client.post("/free", data=body)
                    self.assertEqual(await response.text(), "accepted")
                stop.assert_not_called()
                await client.post("/free", json={"unload_models": True})
                await client.post("/api/free", json={"free_memory": True})
                self.assertEqual(stop.call_count, 2)


class RuntimeNodeTest(unittest.TestCase):
    def test_residency_capability_is_not_a_runtime_failure(self):
        node = load_plugin_module("runtime_node")
        residency = load_plugin_module("residency")
        from comfy import model_management
        gpu = dict(name="GPU", library="tela.dll", version="0.5.20", abi_version=5)
        with (patch.object(node, "resolve_runtime", return_value=(pathlib.Path("tela.exe"), "PATH")),
              patch.object(node, "_verify_runtime_files"),
              patch.object(node, "probe_tela_runtime", return_value=gpu),
              patch.object(model_management, "get_torch_device", return_value=Mock(type="cuda")) as device,
              patch.object(residency, "_workers", {}),
              patch.object(residency, "_memory_hook_active", True)):
            result = node.check_runtime_status()
            self.assertTrue(result["residency_available"])
            self.assertIn("Resident workers: none started in this ComfyUI session.", result["status"].splitlines())
            self.assertEqual(result["residency_workers"], [])
            worker = residency.ResidentWorker("cuda:0")
            worker.stats.update(parks=2, closes=1, last_close={"reason": "still short after park", "at": 0})
            residency._workers["cuda:0"] = worker
            result = node.check_runtime_status()
            self.assertIn("Resident workers: cuda:0 stopped · 2 parks · 1 close · last close: still short after park",
                          result["status"].splitlines())
            self.assertEqual(result["residency_workers"][0]["parks"], 2)
            self.assertFalse(result["residency_workers"][0]["running"])
            device.return_value = Mock(type="cpu")
            self.assertFalse(node.check_runtime_status()["residency_available"])
            device.return_value = Mock(type="cuda")
            residency._memory_hook_active = False
            result = node.check_runtime_status()
            self.assertTrue(result["runtime_ready"])
            self.assertFalse(result["residency_available"])
            self.assertIn("memory hook unavailable", result["summary"])

    def test_each_visible_gpu_is_checked_even_when_the_first_fails(self):
        node = load_plugin_module("runtime_node")
        from comfy import model_management
        good = dict(name="RTX 5080", library="tela.dll", version="0.6.1", abi_version=5, support="supported")
        bad = dict(good, name="RTX 2080", support="no_kernel_image", kernel_image_ok=False)
        exe = pathlib.Path("tela.exe")
        def check(*devices, default=0):
            with (patch.object(node, "resolve_runtime", return_value=(exe, "PATH")),
                  patch.object(node, "_verify_runtime_files"),
                  patch.object(model_management, "get_torch_device", return_value=Mock(type="cuda", index=default)),
                  patch.object(node, "visible_cuda_count", return_value=len(devices)),
                  patch.object(node, "probe_tela_runtime", side_effect=devices) as probe):
                result = node._check_engine()
                self.assertEqual(probe.call_count, len(devices))
                if len(devices) > 1:
                    probe.assert_called_with(exe, device=1)
                return result
        for pair in ((bad, good), (good, bad), (RuntimeError("driver error"), good), (good, OSError("timeout"))):
            result = check(*pair)
            self.assertTrue(result["runtime_ready"] and result["gpu_warning"])
            self.assertIn("1/2 GPUs available", result["summary"])
            self.assertIn("cuda:1", result["status"])
        self.assertIn("Default cuda:1 unavailable", check(good, bad, default=1)["summary"])
        for pair in ((bad,), (bad, bad)):
            result = check(*pair)
            self.assertTrue(result["gpu_incompatible"])
            self.assertFalse(result["runtime_ready"])
            self.assertNotIn("download", result)
        result = check(bad, RuntimeError("driver error"))
        self.assertFalse(result["gpu_incompatible"] or result["runtime_ready"])
        self.assertFalse(check(good, good)["gpu_warning"])

    def test_unknown_gpu_count_keeps_the_single_probe_warning(self):
        node = load_plugin_module("runtime_node")
        gpu = dict(name="RTX 2080 Ti", library="tela.dll", version="0.6.1", abi_version=5)
        note = "This Tela build has no kernels for RTX 2080 Ti"

        def check(**fields):
            with (patch.object(node, "resolve_runtime", return_value=(pathlib.Path("tela.exe"), "PATH")),
                  patch.object(node, "_verify_runtime_files"),
                  patch.object(node, "visible_cuda_count", return_value=0),
                  patch.object(node, "probe_tela_runtime", return_value={**gpu, **fields})):
                return node.check_runtime_status()

        result = check(support="no_kernel_image", kernel_image_ok=False, cc=75, built_for="86,89,120")
        self.assertTrue(result["runtime_ready"])
        for text in (result["status"], result["summary"]):
            self.assertIn(f"{note} (sm_75). It was built for 86,89,120. If Tela supports this GPU", text)
        # read_doctor_text() passes on neither the architecture nor the list.
        self.assertIn(f"{note}. If Tela supports this GPU", check(support="no_kernel_image", built_for=None)["summary"])
        result = check(support="cuda_error", kernel_image_ok=False, kernel_image_error="cudaErrorMemoryAllocation")
        self.assertIn("could not load its test kernel on this GPU: cudaErrorMemoryAllocation", result["status"])
        self.assertNotIn("kernel", result["summary"])
        self.assertIn("architecture as unsupported.", check(support="unsupported", kernel_image_ok=True)["status"])
        self.assertNotIn("kernel", check(support="supported", kernel_image_ok=True)["status"])

    def test_status_ends_with_the_plugin_version_with_and_without_a_runtime(self):
        node = load_plugin_module("runtime_node")
        project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        gpu = dict(name="GPU", library="tela.dll", version="0.5.25", abi_version=5)
        for found in (dict(return_value=(pathlib.Path("tela.exe"), "PATH")), dict(side_effect=RuntimeError("Tela is missing."))):
            with (self.subTest(found=found), patch.object(node, "resolve_runtime", **found),
                  patch.object(node, "_verify_runtime_files"), patch.object(node, "probe_tela_runtime", return_value=gpu)):
                status = node.check_runtime_status()["status"]
            name, version = status.splitlines()[-1].split(" ")
            self.assertEqual(name, "ComfyUI-Mie-Tela")
            self.assertIn(f'version = "{version}"', project.splitlines())
            # The page reads the state of older outputs from the first line.
            self.assertTrue(status.startswith(("Runtime ready:", "Tela is missing.")))

    def test_imports_cleanly_when_prompt_server_instance_is_none(self):
        runtime_node = load_plugin_module("runtime_node")
        self.assertTrue(hasattr(runtime_node, "TelaCheckRuntime"))

        spec = importlib.util.spec_from_file_location(PACKAGE_NAME, ROOT / "__init__.py")
        init_mod = importlib.util.module_from_spec(spec)
        init_mod.__path__ = [str(ROOT)]
        sys.modules[PACKAGE_NAME] = init_mod
        spec.loader.exec_module(init_mod)
        coro = init_mod.comfy_entrypoint()
        try:
            coro.send(None)
        except StopIteration as done:
            ext = done.value
        coro2 = ext.get_node_list()
        try:
            coro2.send(None)
        except StopIteration as done2:
            nodes = done2.value
        core_names = [
            "TelaRuntimeSettingsV2", "TelaUpscalerOptionsV2", "TelaRef2VAFramePinsV2",
            "TelaColorMatch", "TelaH3Soft",
            "TelaFaceDetection", "TelaFaceBlend",
            "TelaMagi2Options", "TelaMagi2Video",
            "TelaIdeogramImage", "TelaImageUpscaler", "TelaVideoUpscaler", "TelaViggleRemake",
            "TelaIdeogramOptions", "TelaH3ImageOptions", "TelaViggleOptions", "TelaUpscalerOptions",
            "TelaIdeogramImageV2", "TelaH3ImageV2", "TelaViggleRemakeV2", "TelaImageUpscalerV2", "TelaVideoUpscalerV2",
            "TelaFL2VASampler", "TelaRef2VASampler", "TelaCheckRuntime", "TelaAddLoRA",
            "TelaRender", "TelaH3Sampler", "TelaPikaLatent", "TelaRefineLatent", "TelaImage",
            "TelaFL2VASamplerV2", "TelaRef2VASamplerV2", "TelaH3Models", "TelaH3Canvas",
            "TelaRuntimeSettings", "TelaWindowSettings", "TelaPreviewSettings", "TelaGuidanceSettings", "TelaSpectralSettings",
            "TelaPrefixNoiseOptions",
            "TelaFL2VAReferences", "TelaRef2VAReferencesV2", "TelaRefModOptions", "TelaCreateRefMod",
            "TelaStepCacheSettings", "TelaTuningSettings", "TelaIdeogramCanvasV2", "TelaRefVSRSettings", "TelaRefVSRVideo",
            "TelaVideoEncodingOptions",
            "TelaRef2VAReferences", "TelaRef2VAFramePins", "TelaRef2VATailPins", "TelaJoinH3Segments", "TelaPrepareContinuation",
            "TelaSegmentSamplerV1", "TelaDriftControl", "TelaContinuationSettings", "TelaNativeUpscaleSettings",
            "TelaLoadLatentFromOutput", "TelaExtendSettings", "TelaControlNetSettings", "TelaDubVideo",
        ]
        self.assertCountEqual([node.__name__ for node in nodes], core_names)

    def test_register_routes_is_idempotent(self):
        runtime_node = load_plugin_module("runtime_node")
        post = Mock(side_effect=lambda _path: (lambda fn: fn))
        get = Mock(side_effect=lambda _path: (lambda fn: fn))
        fake_server = types.SimpleNamespace(routes=types.SimpleNamespace(post=post, get=get), add_on_prompt_handler=Mock())
        runtime_node.register_routes(fake_server)
        runtime_node.register_routes(fake_server)
        post.assert_called_once_with("/mie/tela/check-runtime")
        get.assert_called_once_with("/mie/tela/refmod-info")
        fake_server.add_on_prompt_handler.assert_called_once_with(runtime_node.normalize_prompt_model_paths)

    def test_shared_runtime_is_authoritative_and_read_only(self):
        runtime = load_plugin_module("runtime_node")
        backend = load_plugin_module("backend")
        install = load_plugin_module("install")
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            shared = root / "tela-runtime"
            catalog = json.loads((ROOT / "runtime_release.json").read_text("utf8"))
            (root / "runtime_release.json").write_text(json.dumps(catalog), "utf8")
            external = next(r for r in catalog["win32"] if r["version"] == "v0.5.8")
            managed = next(r for r in catalog["win32"] if r.get("cuda") == "cu134" and install.is_automatic(r))
            for parent, item in ((shared, external), (root / ".runtime", managed)):
                for rel in install.required_runtime_files(item):
                    path = install.runtime_directory(parent, item) / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            marker = shared / "active.json"
            marker.write_text(json.dumps({"active": external["version"]}), "utf8")
            exe = install.runtime_directory(shared, external) / "bin/tela.exe"
            info = dict(library=str(exe.with_name("h3.dll")), version="0.5.8", abi_version=5)
            with (patch.object(sys, "platform", "win32"), patch("platform.machine", return_value="AMD64"),
                  patch.object(runtime, "__file__", str(root / "runtime_node.py")),
                  patch.object(backend, "__file__", str(root / "backend.py")),
                  patch.dict(os.environ, {"TELA_EXECUTABLE": "", "TELA_HOME": str(shared)}),
                  patch.object(sys.modules["folder_paths"], "models_dir", str(root / "models"), create=True),
                  patch.object(backend, "manual_runtime_identity", return_value=("0.5.8", 5)) as identity,
                  patch.object(runtime, "probe_tela_runtime", return_value=info),
                  patch.object(runtime, "update_runtime") as update,
                  patch.object(runtime, "rollback_runtime") as rollback):
                for home in (str(shared), ""):
                    os.environ["TELA_HOME"] = home
                    self.assertEqual(backend.find_executable(), exe)
                    result = runtime.check_runtime_status()
                    self.assertTrue(result["runtime_ready"])
                    self.assertEqual(result["source"], "shared")
                    self.assertEqual(result["active_build"], "cu128")
                    self.assertNotIn("previous_version", result)
                    self.assertNotIn("recommended", result["status"])
                    self.assertEqual(runtime.runtime_build_choices(root)["choices"], [])
                    for operation in (runtime.update_runtime_status, runtime.rollback_runtime_status):
                        with self.assertRaisesRegex(RuntimeError, "Shared"):
                            operation(lambda _: None)
                update.assert_not_called()
                rollback.assert_not_called()
                marker.write_text("[]", "utf8")
                identity.return_value = (managed["version"][1:], managed["abi"])
                self.assertEqual(backend.resolve_runtime(root)[1], "managed")

    def test_manual_abi5_requires_qwen_scales(self):
        runtime = load_plugin_module("runtime_node")
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            for name in (*runtime.COMMON_RUNTIME_ASSETS, "bin/tela.exe", "bin/tela.dll"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            with patch.object(sys, "platform", "win32"):
                with self.assertRaisesRegex(FileNotFoundError, "qwen3vl"):
                    runtime._verify_runtime_files(root / "bin/tela.exe", None, abi=5)
                (root / "assets/qwen3vl-act-scales.safetensors").touch()
                runtime._verify_runtime_files(root / "bin/tela.exe", None, abi=5)

    def test_linux_runtime_check_requires_bundled_tokenizer(self):
        runtime_node = load_plugin_module("runtime_node")
        with tempfile.TemporaryDirectory() as folder:
            bin_dir = pathlib.Path(folder) / "bin"
            bin_dir.mkdir(parents=True)
            exe = bin_dir / "tela"
            exe.write_bytes(b"elf")
            lib_dir = bin_dir.parent / "lib"
            lib_dir.mkdir()
            (lib_dir / "libh3.so").write_bytes(b"so")
            with patch.object(runtime_node, "resolve_runtime", return_value=(exe, "PATH")), \
                 patch.object(sys, "platform", "linux"):
                result = runtime_node.check_runtime_status()
                self.assertFalse(result["runtime_ready"])
                self.assertIn("vocab.json", result["status"])

    def test_custom_windows_executable_allows_system_cuda_dlls(self):
        runtime_node = load_plugin_module("runtime_node")
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            for rel in (
                "bin/tela.exe",
                "bin/h3.dll",
                "bin/tela.dll",
                "assets/qwen2-tokenizer/vocab.json",
                "assets/qwen2-tokenizer/merges.txt",
                "assets/h3-act-scales.safetensors",
            ):
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"ok")
            exe = root / "bin" / "tela.exe"
            with patch.dict(os.environ, {"TELA_EXECUTABLE": str(exe)}), \
                 patch.object(runtime_node, "resolve_runtime", return_value=(exe, "TELA_EXECUTABLE")), \
                 patch.object(sys, "platform", "win32"), \
                 patch.object(runtime_node, "probe_tela_runtime", return_value={
                     "name": "RTX 5080", "abi_version": 2, "version": "0.4.8", "library": str(exe.with_name("h3.dll")),
                 }):
                result = runtime_node.check_runtime_status()
                self.assertTrue(result["runtime_ready"])

    def test_execute_returns_structured_tela_runtime_ui_payload(self):
        runtime_node = load_plugin_module("runtime_node")
        sample = {"runtime_ready": True, "summary": "RTX 5080", "status": "Runtime ready"}
        with patch.object(runtime_node, "check_runtime_status", return_value=sample):
            output = runtime_node.TelaCheckRuntime.execute()
            self.assertEqual(output.args, (True, "Runtime ready"))
            self.assertEqual(output.ui["tela_runtime"], (sample,))
            self.assertEqual(output.ui["text"], ("Runtime ready",))


    def test_flat_linux_runtime_uses_assets_beside_executable(self):
        runtime_node = load_plugin_module("runtime_node")
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder) / "tela-runtime"
            for name in ("tela", "libh3.so", *runtime_node.COMMON_RUNTIME_ASSETS):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            with patch.object(sys, "platform", "linux"):
                runtime_node._verify_runtime_files(root / "tela", managed_root=None)

    def test_prompt_names_match_installed_paths_in_both_directions(self):
        nodes = load_plugin_module("nodes")
        categories = {
            "diffusion_models": "MiniMax-H3/model.safetensors",
            "loras": "MiniMax-H3/adapter.safetensors",
            "latent_upscale_models": "H3/upscale.safetensors",
        }
        for host_path, saved_path in ((posixpath, ntpath), (ntpath, posixpath)):
            with self.subTest(host=host_path.__name__), patch.object(
                nodes.folder_paths, "get_filename_list",
                side_effect=lambda key: [host_path.normpath(categories[key])],
            ):
                graph = {
                    "1": {"class_type": "MieTelaFL2VASampler", "inputs": {
                        "checkpoint": saved_path.normpath(categories["diffusion_models"]),
                    }},
                    "2": {"class_type": "MieTelaAddLoRA", "inputs": {"lora": saved_path.normpath(categories["loras"])}},
                    "3": {"class_type": "LatentUpscaleModelLoader", "inputs": {
                        "model_name": saved_path.normpath(categories["latent_upscale_models"]),
                    }},
                    "4": {"class_type": "MieTelaAddLoRA", "inputs": {"lora": "Different/adapter.safetensors"}},
                }
                data = {"prompt": graph}
                self.assertIs(nodes.normalize_prompt_model_paths(data), data)
                self.assertEqual(graph["1"]["inputs"]["checkpoint"], host_path.normpath(categories["diffusion_models"]))
                self.assertEqual(graph["2"]["inputs"]["lora"], host_path.normpath(categories["loras"]))
                self.assertEqual(graph["3"]["inputs"]["model_name"], host_path.normpath(categories["latent_upscale_models"]))
                self.assertEqual(graph["4"]["inputs"]["lora"], "Different/adapter.safetensors")

    def test_unrelated_prompt_does_not_rewrite_native_loader(self):
        nodes = load_plugin_module("nodes")
        model_name = ntpath.join("H3", "upscale.safetensors")
        loader = {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": model_name}}
        with patch.object(nodes.folder_paths, "get_filename_list") as list_models:
            nodes.normalize_prompt_model_paths({"prompt": {"1": loader}})
        list_models.assert_not_called()
        self.assertEqual(loader["inputs"]["model_name"], model_name)


class ModelDropdownTest(unittest.IsolatedAsyncioTestCase):
    async def test_every_model_dropdown_accepts_names_from_another_system(self):
        nodes = load_plugin_module("nodes")
        extension = load_plugin_module("__init__").TelaExtension()
        found = set()

        def check(node_id, inputs, parent=""):
            for item in inputs or ():
                name = parent + item.id
                for option in item.get("options") or ():
                    if isinstance(option, dict):
                        check(node_id, option["inputs"], name + ".")
                    elif isinstance(option, str) and option.startswith("folder/"):
                        node = {"class_type": node_id, "inputs": {name: option.replace("/", "\\")}}
                        nodes.normalize_prompt_model_paths({"prompt": {"1": node}})
                        with self.subTest(node=node_id, input=name):
                            self.assertEqual(node["inputs"][name], option)
                        found.add((node_id, name))

        with patch.object(nodes.folder_paths, "get_filename_list",
                          side_effect=lambda category: [f"folder/{category}.safetensors"]):
            for node in await extension.get_node_list():
                schema = node.define_schema()
                check(schema.node_id, schema.inputs)
        self.assertLessEqual({("MieTelaH3Models", "checkpoint"), ("MieTelaNativeUpscaleSettings", "upscale_model"),
                              ("MieTelaControlNetSettings", "model")}, found)


class RecommendedVersionTest(unittest.TestCase):
    def setUp(self):
        self.node = load_plugin_module("runtime_node")
        self.backend = load_plugin_module("backend")
        self.install = load_plugin_module("install")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name).resolve()
        self.runtime = self.root / ".runtime"
        self.enterContext(patch.object(sys, "platform", "win32"))
        self.enterContext(patch("platform.machine", return_value="AMD64"))
        self.enterContext(patch.object(self.node, "__file__", str(self.root / "runtime_node.py")))
        self.enterContext(patch.object(self.backend, "__file__", str(self.root / "backend.py")))
        self.enterContext(patch.object(self.backend, "_shared_runtime_root", return_value=None))
        self.enterContext(patch.dict(os.environ, TELA_EXECUTABLE="", TELA_HOME=""))

    def release(self, version, build="cu128", recommended=True):
        return dict(version=version, cuda=build, recommended=recommended, abi=5, name=f"tela-{version}-{build}.zip")

    def check(self, active, releases, *, source="managed", driver=13000):
        """Install and activate one of the releases in the manifest. Return the recommendation in the check result."""
        (self.root / "runtime_release.json").write_text(json.dumps({"win32": releases}), "utf8")
        for name in self.install.required_runtime_files(active):
            path = self.install.runtime_directory(self.runtime, active) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.install.activate_runtime(self.runtime, self.install.runtime_key(active))
        version = active["version"].lstrip("v")
        gpu = dict(name="GPU", library="tela.dll", version=version, abi_version=5)
        with (patch.object(self.backend, "manual_runtime_identity", return_value=(version, 5)),
              patch.object(self.node, "probe_tela_runtime", return_value=gpu),
              patch.object(self.node, "detect_cuda_driver_version", return_value=driver)):
            result = self.node.check_runtime_status()
        self.assertTrue(result["runtime_ready"], result["status"])
        self.assertEqual(result["source"], source)
        lines = [line for line in result["status"].splitlines() if "recommended" in line]
        self.assertEqual([part for part in result["summary"].split(" · ") if "recommended" in part], lines)
        return lines

    def test_an_older_managed_runtime_gets_the_recommended_version_of_its_build(self):
        for build, other in (("cu128", "cu134"), ("cu134", "cu128")):
            releases = [self.release("v0.9.3", other), self.release("v0.9.2", build),
                        self.release("v0.9.1", build, recommended=False), self.release("v0.9.0", build)]
            for active in releases[2:]:
                with self.subTest(build=build, active=active["version"]):
                    self.assertEqual(self.check(active, releases),
                                     ["Tela v0.9.2 is recommended. Click Update Tela to install it."])

    def test_the_recommended_and_a_newer_runtime_get_no_hint(self):
        newest, older = self.release("v0.9.2"), self.release("v0.9.0")
        self.assertEqual(self.check(newest, [newest, older]), [])
        optional = self.release("v0.9.1", recommended=False)
        self.assertEqual(self.check(optional, [optional, older]), [])

    def test_a_manual_runtime_gets_no_hint(self):
        releases = [self.release("v0.9.2"), self.release("v0.9.0")]
        self.assertEqual(len(self.check(releases[1], releases)), 1)
        executable = str(self.install.runtime_directory(self.runtime, releases[1]) / "bin/tela.exe")
        with patch.dict(os.environ, TELA_EXECUTABLE=executable):
            self.assertEqual(self.check(releases[1], releases, source="TELA_EXECUTABLE"), [])
        self.install.write_selection(self.runtime / self.install.MANUAL_RUNTIME, {"executable": executable})
        self.assertEqual(self.check(releases[1], releases, source="manual"), [])

    def test_a_build_that_the_driver_cannot_run_is_not_recommended(self):
        releases = [self.release("v0.9.2", "cu134"), self.release("v0.9.0", "cu134")]
        for driver, count in ((13000, 1), (12080, 0), (None, 0)):
            with self.subTest(driver=driver):
                self.assertEqual(len(self.check(releases[1], releases, driver=driver)), count)


if __name__ == "__main__":
    unittest.main()
