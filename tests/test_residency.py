import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from _comfy_stubs import load_plugin_module


residency = load_plugin_module("residency")


class ResidentWorkerTest(unittest.TestCase):
    def test_unload_waits_for_result_while_pressure_leaves_active_worker_alone(self):
        worker = residency.ResidentWorker("cuda:0")
        worker.process = Mock()
        worker._close = Mock()
        worker._send = Mock()
        self.assertTrue(worker._claim(wait=False))
        worker.release_for_pressure(lambda: False)
        worker._send.assert_not_called()
        worker.request_stop()
        worker.request_stop()
        worker._close.assert_not_called()
        worker._finish()
        worker._close.assert_called_once()
        self.assertFalse(worker.busy)
        self.assertFalse(worker.pending_stop)

    def test_pressure_checks_headroom_and_restores_idle_state(self):
        worker = residency.ResidentWorker("cuda:0")
        worker.process = Mock()
        worker._close = Mock()
        worker._send = Mock()
        worker._wait = Mock()
        worker.release_for_pressure(lambda: True)
        worker._send.assert_not_called()
        worker.release_for_pressure(Mock(side_effect=[False, True]))
        worker._send.assert_called_once_with("park")
        worker._close.assert_not_called()
        self.assertFalse(worker.busy)

    @unittest.skipUnless(sys.platform == "win32", "covers Windows DLL loader and stdin interaction")
    def test_worker_can_import_native_dependencies_after_receiving_a_command(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            response = root / "response.json"
            config = root / "render.json"
            config.write_text(json.dumps({
                "library": str(root / "missing-h3.dll"), "width": 32, "height": 32,
                "frames": 5, "vram_budget": "auto",
            }), encoding="utf-8")
            worker = Path(residency.__file__).with_name("latent_worker.py")
            message = dict(operation="render", response=str(response), config=str(config),
                           output=str(root / "result"), device=0)
            with subprocess.Popen([sys.executable, str(worker), "--worker"], cwd=root, stdin=subprocess.PIPE,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, encoding="utf-8",
                                  creationflags=subprocess.CREATE_NO_WINDOW) as process:
                try:
                    process.stdin.write(json.dumps(message) + "\n")
                    process.stdin.flush()
                    process.wait(timeout=8)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
            result = json.loads(response.read_text(encoding="utf-8"))
            self.assertFalse(result["ok"])
            self.assertIn("missing-h3.dll", result["message"])
