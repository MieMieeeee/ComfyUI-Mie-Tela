"""Minimal ComfyUI stubs so unit tests can import node modules outside ComfyUI."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import tempfile
import types

import torch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "_mie_tela_test_pkg"


def load_plugin_module(name: str):
    install_comfy_stubs()
    if PACKAGE_NAME not in sys.modules:
        pkg = types.ModuleType(PACKAGE_NAME)
        pkg.__path__ = [str(ROOT)]
        pkg.__package__ = PACKAGE_NAME
        sys.modules[PACKAGE_NAME] = pkg
    full_name = f"{PACKAGE_NAME}.{name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


def install_comfy_stubs():
    if "comfy_api" in sys.modules:
        return

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_filename_list = lambda category: []
    folder_paths.get_full_path_or_raise = lambda category, name: name
    sandbox = tempfile.TemporaryDirectory(prefix="mie-tela-tests-")
    folder_paths.get_temp_directory = lambda: sandbox.name
    folder_paths.get_output_directory = lambda: sandbox.name
    folder_paths.get_folder_paths = lambda category: []
    sys.modules.setdefault("folder_paths", folder_paths)

    comfy = types.ModuleType("comfy")
    model_management = types.ModuleType("comfy.model_management")
    model_management.throw_exception_if_processing_interrupted = lambda: None
    model_management.get_torch_device = lambda: torch.device("cpu")
    model_management.unload_all_models = lambda: None
    model_management.soft_empty_cache = lambda: None
    comfy.model_management = model_management
    comfy.sd = types.ModuleType("comfy.sd")
    comfy.sd.CLIPType = types.SimpleNamespace(MINIMAX="minimax")
    comfy.utils = types.ModuleType("comfy.utils")
    comfy.utils.ProgressBar = lambda total: types.SimpleNamespace(update=lambda count: None)
    comfy.samplers = types.SimpleNamespace(SCHEDULER_NAMES=["simple", "karras"])
    comfy.cli_args = types.ModuleType("comfy.cli_args")
    comfy.cli_args.args = types.SimpleNamespace(disable_metadata=False)
    sys.modules.setdefault("comfy", comfy)
    sys.modules.setdefault("comfy.model_management", model_management)
    sys.modules.setdefault("comfy.sd", comfy.sd)
    sys.modules.setdefault("comfy.utils", comfy.utils)
    sys.modules.setdefault("comfy.cli_args", comfy.cli_args)

    class ExecutionBlocker:
        def __init__(self, message):
            self.message = message

    graph_utils = types.ModuleType("comfy_execution.graph_utils")
    graph_utils.ExecutionBlocker = ExecutionBlocker
    sys.modules.setdefault("comfy_execution.graph_utils", graph_utils)

    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(instance=None)
    sys.modules.setdefault("server", server)

    class _Slot(dict):
        # An attribute, so that comparisons with plain dictionaries keep working.
        io_type = ""

        @property
        def id(self):
            return self["id"]

    class _Port:
        io_type = ""

        @classmethod
        def Input(cls, name, **kwargs):
            slot = _Slot(id=name, **kwargs)
            slot.io_type = cls.io_type or ",".join(kind.io_type for kind in kwargs.get("types", ()))
            return slot

        @classmethod
        def Output(cls, name="", **kwargs):
            slot = _Slot(id=name, **kwargs)
            slot.io_type = cls.io_type
            return slot

    def port(io_type):
        return type("Port", (_Port,), {"io_type": io_type})

    class _DynamicCombo(_Port):
        @staticmethod
        def Option(name, inputs):
            return {"name": name, "inputs": inputs}

    class _Autogrow(_Port):
        @staticmethod
        def TemplatePrefix(**kwargs):
            return kwargs

    @dataclass
    class Schema:
        node_id: str
        display_name: str = ""
        category: str = ""
        description: str = ""
        inputs: list = None
        outputs: list = None
        hidden: list = None
        is_output_node: bool = False
        is_deprecated: bool = False
        not_idempotent: bool = False
        enable_expand: bool = False

    class NodeOutput:
        def __init__(self, *args, ui=None, **kwargs):
            self.args = args
            self.ui = ui
            self.kwargs = kwargs

    class ComfyNode:
        hidden = types.SimpleNamespace(prompt=None, unique_id=None, extra_pnginfo=None)

    class ComfyExtension:
        async def on_load(self):
            pass

        async def get_node_list(self):
            return []

    io_mod = types.SimpleNamespace(
        ComfyNode=ComfyNode,
        Schema=Schema,
        NodeOutput=NodeOutput,
        Custom=port,
        Combo=port("COMBO"),
        DynamicCombo=_DynamicCombo,
        NumberDisplay=types.SimpleNamespace(slider="slider"),
        Float=port("FLOAT"),
        Int=port("INT"),
        String=port("STRING"),
        Boolean=port("BOOLEAN"),
        Image=port("IMAGE"),
        Mask=port("MASK"),
        Video=port("VIDEO"),
        Audio=port("AUDIO"),
        Latent=port("LATENT"),
        LatentUpscaleModel=port("LATENT_UPSCALE_MODEL"),
        Vae=port("VAE"),
        Sampler=port("SAMPLER"),
        Sigmas=port("SIGMAS"),
        Conditioning=port("CONDITIONING"),
        MultiType=_Port,
        Autogrow=_Autogrow,
        Hidden=types.SimpleNamespace(prompt="prompt", unique_id="unique_id", extra_pnginfo="extra_pnginfo"),
    )
    ui_mod = types.SimpleNamespace(PreviewText=lambda text: {"text": (text,)})
    input_impl = types.SimpleNamespace(
        VideoFromFile=lambda path: ("file", path),
        VideoFromComponents=lambda comp: comp,
    )
    types_mod = types.SimpleNamespace(
        VideoContainer=types.SimpleNamespace(MP4="mp4"),
        VideoCodec=types.SimpleNamespace(AUTO="auto"),
        VideoComponents=lambda **kw: types.SimpleNamespace(**kw),
    )

    comfy_api = types.ModuleType("comfy_api")
    latest = types.ModuleType("comfy_api.latest")
    latest.ComfyExtension = ComfyExtension
    latest.io = io_mod
    latest.ui = ui_mod
    latest.InputImpl = input_impl
    latest.Types = types_mod
    comfy_api.latest = latest
    sys.modules.setdefault("comfy_api", comfy_api)
    sys.modules.setdefault("comfy_api.latest", latest)
