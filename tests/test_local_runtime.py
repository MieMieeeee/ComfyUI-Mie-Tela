import asyncio
from contextlib import asynccontextmanager, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

from aiohttp import ClientError, web
from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from _comfy_stubs import load_plugin_module


class LocalRuntimeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.node = load_plugin_module("runtime_node")
        self.backend = load_plugin_module("backend")
        self.install = load_plugin_module("install")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.runtime = self.root / ".runtime"
        shutil.copy(ROOT / "runtime_release.json", self.root)
        self.enterContext(patch.object(self.node, "__file__", str(self.root / "runtime_node.py")))
        self.enterContext(patch.object(self.node, "_runtime_job", None))
        self.enterContext(patch.object(self.node, "runtime_cache_key", return_value=None))
        self.enterContext(patch.dict(os.environ, TELA_EXECUTABLE="", TELA_HOME="", GITHUB_ENDPOINT=""))
        self.enterContext(patch.object(self.backend, "_shared_runtime_root", return_value=None))
        self.enterContext(patch.object(self.backend, "manual_runtime_identity", return_value=("0.5.20", 5)))
        self.enterContext(patch.object(self.node, "manual_runtime_identity", self.backend.manual_runtime_identity))
        self.enterContext(patch.object(self.node, "probe_tela_runtime",
                                       return_value=dict(abi_version=5, library="tela.dll", version="0.5.20")))
        self.enterContext(patch("platform.machine", return_value="ARM64"))
        self.exe = self.root / "custom" / "bin" / ("tela.exe" if sys.platform == "win32" else "tela")
        self.exe.parent.mkdir(parents=True)
        self.exe.touch()
        for item in self.node.COMMON_RUNTIME_ASSETS + ("assets/qwen3vl-act-scales.safetensors",):
            p = self.root / "custom" / item
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        lib = self.root / "custom" / ("bin/tela.dll" if sys.platform == "win32" else "lib/libtela.so")
        lib.parent.mkdir(exist_ok=True)
        lib.touch()

    def test_explicit_arm_build_checks_identity_without_enabling_downloads(self):
        self.assertIsNone(self.install.load_runtime_release(self.root))
        with patch.dict(os.environ, TELA_EXECUTABLE=str(self.exe)):
            self.assertEqual(self.backend.resolve_runtime(self.root), (self.exe, "TELA_EXECUTABLE"))
            self.assertEqual(self.node.runtime_build_choices(self.root)["choices"], [])
            for identity in (("0.5.20", 4), ("0.5.99", 5)):
                with patch.object(self.backend, "manual_runtime_identity", return_value=identity):
                    with self.assertRaisesRegex(RuntimeError, "not approved"):
                        self.backend.resolve_runtime(self.root)
        with self.assertRaisesRegex(RuntimeError, "No managed build"):
            self.backend.resolve_runtime(self.root)

    @unittest.skipUnless(sys.platform == "win32", "Windows common file dialog")
    def test_embedded_windows_picker_requires_desktop_confirmation(self):
        import ctypes as c
        picker = load_plugin_module("runtime_picker")
        def choose(dialog):
            form = dialog._obj
            self.assertEqual(form.lStructSize, 152 if c.sizeof(c.c_void_p) == 8 else 88)
            target = c.c_void_p.from_address(c.addressof(form) + type(form).lpstrFile.offset).value
            c.memmove(target, c.create_unicode_buffer(str(self.exe)), (len(str(self.exe)) + 1) * 2)
            return 1

        with (patch.object(c.windll.comdlg32, "GetOpenFileNameW", side_effect=choose),
              patch.object(c.windll.user32, "MessageBoxW", side_effect=[7, 6])):
            self.assertIsNone(picker.pick_windows())
            self.assertEqual(picker.pick_windows(), str(self.exe))

    def test_selection_survives_cancel_failure_and_disconnect(self):
        with patch.object(self.node, "pick_local_executable", return_value=str(self.exe)) as pick:
            self.node.select_local_runtime(self.root, lambda event: None)
            self.assertEqual(self.backend.resolve_runtime(self.root), (self.exe, "manual"))
            self.assertTrue(self.node.check_runtime_status()["external"])
            self.assertEqual(self.node.runtime_build_choices(self.root)["source"], "manual")
            pick.return_value = None
            self.node.select_local_runtime(self.root, lambda event: None)
            pick.return_value = str(self.exe)
            with patch.object(self.node, "probe_tela_runtime", side_effect=RuntimeError("CUDA failed")):
                with self.assertRaisesRegex(RuntimeError, "CUDA failed"):
                    self.node.select_local_runtime(self.root, lambda event: None)
            self.assertEqual(self.install.manual_executable(self.root), self.exe)
            self.exe.unlink()
            self.assertEqual(self.node.check_runtime_status()["source"], "manual")
            self.node.local_runtime_status(lambda event: None, action="disconnect")
            self.assertIsNone(self.install.manual_executable(self.root))

    async def test_browser_cannot_send_an_executable_path(self):
        app = web.Application()
        app.router.add_post("/runtime", self.node.check_runtime_endpoint)
        with patch.object(self.node, "pick_local_executable", return_value=None) as picker:
            from aiohttp.test_utils import make_mocked_request
            remote = make_mocked_request("POST", "/runtime?action=pick", headers={"X-Mie-Tela-Local": "1"})
            remote = remote.clone(remote="192.168.31.150")
            self.assertEqual((await self.node.check_runtime_endpoint(remote)).status, 403)
            async with TestClient(TestServer(app)) as client:
                r = await client.post("/runtime?action=pick", json={"path": str(self.exe)})
                self.assertEqual(r.status, 403)
                picker.assert_not_called()
                headers = {"X-Mie-Tela-Local": "1"}
                r = await client.post("/runtime?action=pick", json={"path": str(self.exe)}, headers=headers)
                await r.read()
                picker.assert_called_once_with()
                self.assertIsNone(self.install.manual_executable(self.root))
                r = await client.post("/runtime?action=archive", data=b"zip", headers=headers)
                self.assertEqual(r.status, 400)

    async def read_preview(self, response):
        while line := await response.content.readline():
            event = json.loads(line)
            if event.get("phase") == "confirm":
                return event
            self.assertEqual(event["event"], "progress", event)
        self.fail("Missing runtime preview")

    @unittest.skipUnless(sys.platform in {"win32", "linux"}, "FFmpeg package platforms")
    async def test_media_install_requires_confirmation_and_cleans_cancelled_upload(self):
        app = web.Application()
        app.router.add_post("/runtime", self.node.check_runtime_endpoint)
        media = load_plugin_module("media_tools")
        headers = {"X-Mie-Tela-Local": "1"}
        with (patch("platform.machine", return_value="x86_64"),
              patch.object(self.node, "CONFIRM_TIMEOUT", 3),
              patch.object(media, "download_archive") as download):
            async with TestClient(TestServer(app)) as client:
                denied = await client.post("/runtime?action=media_install")
                self.assertEqual(denied.status, 403)
                bad = await client.post("/runtime?action=media_archive", data=b"bad", headers=headers)
                self.assertEqual(bad.status, 400)
                pkg = dict(media.package(), size=3)
                with patch.object(self.node, "media_package", return_value=pkg):
                    for action, data in (("media_install", None), ("media_archive", b"zip")):
                        r = await client.post("/runtime?action=" + action, headers=headers, data=data)
                        preview = await self.read_preview(r)
                        self.assertEqual(preview["target"], pkg["name"])
                        token = {"X-Mie-Tela-Token": preview["token"]}
                        self.assertEqual((await client.post("/runtime?action=cancel", headers=token)).status, 200)
                        self.assertIn("cancelled", await r.text())
                        self.assertFalse(any(p.is_file() for p in self.runtime.rglob("*")))
                download.assert_not_called()

    async def test_manual_confirm_requires_request_token_and_cancel_keeps_selection(self):
        app = web.Application()
        app.router.add_post("/runtime", self.node.check_runtime_endpoint)
        with (patch.object(self.node, "pick_local_executable", return_value=str(self.exe)),
              patch.object(self.node, "CONFIRM_TIMEOUT", 3)):
            async with TestClient(TestServer(app)) as client:
                r = await client.post("/runtime?action=pick", headers={"X-Mie-Tela-Local": "1"})
                preview = await self.read_preview(r)
                self.assertIsNone(preview["current"])
                self.assertIn("Tela v0.5.20", preview["target"])
                self.assertIn(str(self.exe), preview["target"])
                self.assertIsNone(self.install.manual_executable(self.root))
                denied = await client.post("/runtime?action=confirm")
                self.assertEqual(denied.status, 409)
                observer = await client.post("/runtime?action=check")
                self.assertEqual(json.loads(await observer.content.readline())["phase"], "waiting")
                headers = {"X-Mie-Tela-Token": preview["token"]}
                self.assertEqual((await client.post("/runtime?action=cancel", headers=headers)).status, 200)
                self.assertIn("cancelled", await r.text())
                self.assertIn("cancelled", await observer.text())
                self.assertIsNone(self.install.manual_executable(self.root))
                self.node.probe_tela_runtime.assert_not_called()

    def test_recommendation_manual_activation_and_rollback(self):
        for system in ("win32", "linux"):
            with (self.subTest(system=system), patch.object(sys, "platform", system),
                  patch("platform.machine", return_value="x86_64"),
                  patch.object(self.node, "detect_cuda_driver_version", return_value=13000),
                  patch.object(self.install, "detect_cuda_driver_version", return_value=13000),
                  patch.object(self.install, "download_archive") as download):
                cat = self.install.load_runtime_release(self.root)
                self.assertEqual(cat["version"], "v0.6.1")
                for build in ("cu128", "cu134"):
                    with self.subTest(build=build), tempfile.TemporaryDirectory() as folder:
                        root = Path(folder)
                        shutil.copy(ROOT / "runtime_release.json", root)
                        rt = root / ".runtime"
                        choices = self.node.runtime_build_choices(root)["choices"]
                        self.assertEqual({(c["build"], c["version"]) for c in choices},
                                         {("cu128", "v0.6.1"), ("cu134", "v0.6.1")})
                        entries = {r["version"]: r for r in self.install.approved_runtime_releases(cat)
                                   if self.install.runtime_build(r) == build}
                        parent = {}
                        for version in ("v0.5.26", "v0.6.3", "v0.5.25", "v0.6.1"):
                            release = entries[version]
                            dest = parent[version] = self.install.runtime_directory(rt, release)
                            for name in self.install.required_runtime_files(release):
                                (dest / name).parent.mkdir(parents=True, exist_ok=True)
                                (dest / name).touch()
                            if version in ("v0.5.26", "v0.6.3"):
                                self.assertIsNone(self.install.managed_runtime(rt, cat))
                        stable = parent["v0.6.1"]
                        self.assertEqual(self.install.update_runtime(root, build=build), stable)
                        for previous in ("v0.5.25", "v0.5.26"):
                            self.install.activate_runtime(rt, self.install.runtime_key(entries[previous]),
                                                          self.install.runtime_key(entries["v0.6.1"]))
                            self.assertEqual(self.install.managed_runtime(rt, cat)[0], parent[previous])
                            choices = self.node.runtime_build_choices(root)["choices"]
                            self.assertTrue(all(c["enabled"] for c in choices))
                            verify = Mock()
                            self.assertEqual(self.install.update_runtime(root, verify=verify), stable)
                            verify.assert_called_once()
                            self.assertEqual(self.install.rollback_runtime(root), parent[previous])
                            self.assertEqual(self.install.managed_runtime(rt, cat)[0], parent[previous])
                        # A newer optional version stays selected; only a rollback leaves it.
                        self.install.activate_runtime(rt, self.install.runtime_key(entries["v0.6.3"]),
                                                      self.install.runtime_key(entries["v0.6.1"]))
                        self.assertEqual(self.install.update_runtime(root), parent["v0.6.3"])
                        self.assertFalse(any(c["enabled"] for c in self.node.runtime_build_choices(root)["choices"]
                                             if c["build"] == build))
                        self.assertEqual(self.install.rollback_runtime(root), stable)
                download.assert_not_called()

    async def test_update_previews_build_before_download_and_expires_safely(self):
        app = web.Application()
        app.router.add_post("/runtime", self.node.check_runtime_endpoint)
        with (patch("platform.machine", return_value="x86_64"),
              patch.object(self.install, "detect_cuda_driver_version", return_value=13000),
              patch.object(self.install, "download_archive") as download,
              patch.object(self.node, "CONFIRM_TIMEOUT", 0.2),
              patch.object(self.node, "current_runtime_label", return_value="Tela v0.5.19 · cu128")):
            async with TestClient(TestServer(app)) as client:
                r = await client.post("/runtime?action=update&cuda=cu134")
                preview = await self.read_preview(r)
                self.assertEqual(preview["current"], "Tela v0.5.19 · cu128")
                self.assertEqual(preview["target"], "Tela v0.6.1 · cu134")
                self.assertIn("cancelled", await r.text())
                download.assert_not_called()

    async def test_cancel_slow_download_before_headers_and_mid_body_then_retry(self):
        with patch("platform.machine", return_value="AMD64"), patch.object(sys, "platform", "win32"):
            release = self.install.load_runtime_release(ROOT)
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as z:
            for name in self.install.required_runtime_files(release):
                z.writestr(name, "data")
        archive = data.getvalue()
        release["sha256"] = hashlib.sha256(archive).hexdigest()
        self.runtime.mkdir()
        self.install.activate_runtime(self.runtime, "v0.5.24", "v0.5.23")
        original = self.install.runtime_selection(self.runtime)
        started = asyncio.Event()
        stopped = asyncio.Event()

        @asynccontextmanager
        async def request(session, url, **kwargs):
            self.assertEqual(url, release["url"])

            async def chunks(size):
                yield archive[:16]
                if phase == "download":
                    await asyncio.sleep(30)
                yield archive[16:]

            try:
                started.set()
                if phase == "connecting":
                    await asyncio.sleep(30)
                yield SimpleNamespace(url=SimpleNamespace(scheme="https"), content_length=len(archive),
                                      content=SimpleNamespace(iter_chunked=chunks))
            finally:
                stopped.set()

        app = web.Application()
        app.router.add_post("/runtime", self.node.check_runtime_endpoint)
        cancel = "/runtime?action=cancel_download"
        with (patch.object(self.node.ClientSession, "get", request),
              patch.object(self.node, "load_runtime_release", return_value=release),
              patch.object(self.install, "load_runtime_release", return_value=release),
              patch.object(self.install, "detect_cuda_driver_version", return_value=12080),
              patch.object(self.node, "current_runtime_label", return_value="Tela v0.5.24"),
              patch.object(self.node, "verify_managed_runtime", return_value=5) as verify,
              patch.object(self.node, "check_runtime_status", return_value={"runtime_ready": True})):
            async with TestClient(TestServer(app)) as client:
                old_token = {}
                for phase in ("connecting", "download", "retry"):
                    started.clear()
                    stopped.clear()
                    stream = await client.post("/runtime?action=update")
                    preview = await self.read_preview(stream)
                    token = {"X-Mie-Tela-Token": preview["token"]}
                    self.assertEqual((await client.post(cancel, headers=token)).status, 409)
                    self.assertEqual((await client.post("/runtime?action=confirm", headers=token)).status, 200)
                    await asyncio.wait_for(started.wait(), 3)
                    if phase == "retry":
                        self.assertIn('"event": "result"', await stream.text())
                        break
                    while True:
                        event = json.loads(await asyncio.wait_for(stream.content.readline(), 3))
                        if event.get("phase") == phase and (phase == "connecting" or event["received"] > 0):
                            break
                    self.assertEqual(event["token"], preview["token"])
                    observer = await client.post("/runtime?action=status")
                    self.assertNotIn("token", json.loads(await observer.content.readline()))
                    self.assertEqual((await client.post(cancel, headers=old_token)).status, 409)
                    self.assertEqual((await client.post(cancel, headers=token)).status, 200)
                    self.assertIn("cancelled", await asyncio.wait_for(stream.text(), 3))
                    self.assertIn("cancelled", await observer.text())
                    self.assertTrue(stopped.is_set())
                    self.assertEqual((await client.post(cancel, headers=token)).status, 409)
                    self.assertEqual(original, self.install.runtime_selection(self.runtime))
                    self.assertFalse(list(self.runtime.glob("install-*")))
                    verify.assert_not_called()
                    old_token = token
        verify.assert_called_once()
        self.assertEqual(self.install.runtime_selection(self.runtime)["active"], release["version"])

    async def test_cancel_ends_the_update_during_the_mirror_and_the_github_download(self):
        endpoint = "https://user:secret@mirror.test/https://github.com"
        github = "https://github.com/sfumato-ai/tela/releases/download/v0.5.25/tela-windows-x86_64.zip"
        mirrored = "https://user:secret@mirror.test/" + github
        release = dict(version="v0.5.25", abi=5, name="tela-windows-x86_64.zip", url=github, sha256="0" * 64)

        def update(report, downloader):
            self.install.install_runtime(self.runtime, release, on_progress=report, downloader=downloader)

        for mirror, expected in (("slow", [mirrored]), ("slow with a full disk", [mirrored]), ("down", [mirrored, github])):
            requests = []
            waiting = asyncio.Event()

            @asynccontextmanager
            async def request(session, url, **kwargs):
                requests.append(url)
                if mirror == "down" and url == mirrored:
                    raise ClientError(f"404, message='Not Found', url='{url}'")
                waiting.set()
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    if mirror == "slow with a full disk":
                        raise OSError("No space left on device")
                    raise
                yield

            with (self.subTest(mirror=mirror), patch.object(self.node.ClientSession, "get", request),
                  patch.dict(os.environ, GITHUB_ENDPOINT=endpoint), redirect_stdout(io.StringIO()) as output,
                  self.assertLogs(self.node.logger, "INFO") as log):
                job = self.node._runtime_job = self.node.RuntimeJob("update", update)
                await asyncio.wait_for(waiting.wait(), 3)
                cancel = SimpleNamespace(query={"action": "cancel_download"}, remote="127.0.0.1",
                                         headers={"X-Mie-Tela-Token": job.token})
                self.assertEqual((await self.node.check_runtime_endpoint(cancel)).status, 200)
                await asyncio.wait_for(job.task, 3)
                self.assertEqual(job.event, {"event": "cancelled"})
                self.assertEqual(requests, expected)
                self.assertEqual(list(self.runtime.iterdir()), [])
                self.assertEqual("Trying GitHub" in output.getvalue(), mirror == "down")
                self.assertIn("Downloading Tela from mirror.test", log.output[1])
                self.assertNotIn("secret", output.getvalue() + "".join(log.output))

    async def test_late_checksum_cannot_overwrite_terminal_events(self):
        for terminal in ("result", "error", "cancelled"):
            def operation(report, terminal=terminal):
                if terminal == "error":
                    raise RuntimeError("test archive error")
                if terminal == "cancelled":
                    raise self.node.ChangeCancelled
                return {"runtime_ready": True}

            job = self.node.RuntimeJob("archive", operation)
            await job.task
            self.assertEqual(job.event["event"], terminal)
            changed = job.changed
            asyncio.get_running_loop().call_soon(job.publish, {"event": "progress", "phase": "checksum"})
            await asyncio.sleep(0)
            self.assertEqual(job.event["event"], terminal)
            self.assertIs(job.changed, changed)
            self.assertFalse(changed.is_set())

    async def test_verified_offline_import_and_bad_upload_keep_current_runtime(self):
        with patch.object(sys, "platform", "win32"):
            catalog = self.install.runtime_catalog(ROOT)
        release = next(r for r in self.install.approved_runtime_releases(catalog)
                       if r["version"] == "v0.5.26" and self.install.runtime_build(r) == "cu128")
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as z:
            for name in self.install.required_runtime_files(release):
                z.writestr(name, "data")
        archive = data.getvalue()
        release["sha256"] = hashlib.sha256(archive).hexdigest()
        app = web.Application()
        app.router.add_post("/runtime", self.node.check_runtime_endpoint)
        with (patch.object(self.node, "load_runtime_release", return_value=catalog),
              patch.object(self.node, "CONFIRM_TIMEOUT", 3),
              patch.object(self.node, "verify_managed_runtime", return_value=5) as verify,
              patch.object(self.node, "detect_cuda_driver_version", return_value=None),
              patch.object(self.node, "check_runtime_status", return_value={"runtime_ready": True}),
              patch.object(self.install, "download_archive") as download,
              patch.object(sys, "platform", "win32")):
            async with TestClient(TestServer(app)) as client:
                for body, expected in [(archive, "result"), (b"tampered", "error")]:
                    r = await client.post("/runtime?action=archive", data=body, headers={"X-Mie-Tela-Local": "1"})
                    if expected == "result":
                        preview = await self.read_preview(r)
                        self.assertEqual(preview["target"], "Tela v0.5.26 · cu128")
                        verify.assert_not_called()
                        self.assertFalse(self.install.runtime_selection(self.runtime))
                        ack = await client.post("/runtime?action=confirm", headers={"X-Mie-Tela-Token": preview["token"]})
                        self.assertEqual(ack.status, 200)
                    body_text = await asyncio.wait_for(r.text(), timeout=5)
                    self.assertEqual(json.loads(body_text.splitlines()[-1])["event"], expected)
                    self.assertFalse(list(self.runtime.glob("upload-*")))
                    self.assertEqual(self.install.runtime_selection(self.runtime)["active"], release["version"])
            verify.assert_called_once()
            download.assert_not_called()
