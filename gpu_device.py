"""Route a render by logical CUDA ordinal without changing ComfyUI's device or environment."""

import torch

FOLLOW = "Follow ComfyUI"


def visible_cuda_count():
    try:
        return torch.cuda.device_count()
    except (AttributeError, RuntimeError, OSError):
        return 0


def device_choices():
    return [FOLLOW, *(f"cuda:{i}" for i in range(visible_cuda_count()))]


def device_handoff(choice=None):
    """Use the same torch.device for the worker pool and ComfyUI memory pressure."""
    if choice is None or choice == FOLLOW:
        from comfy import model_management
        device = model_management.get_torch_device()
        if device.type != "cuda":
            # Preserve Tela's own default on CPU-only ComfyUI hosts.
            return {}
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
    else:
        if choice not in device_choices()[1:]:
            raise ValueError(f"GPU Device {choice!r} is not visible to ComfyUI. Check Runtime or choose {FOLLOW}.")
        device = torch.device(choice)
    return {"device": device}


def native_device(handoff):
    return {"device": handoff["device"].index} if "device" in handoff else {}


def cli_device(handoff):
    return ["--device", str(handoff["device"].index)] if "device" in handoff else []
