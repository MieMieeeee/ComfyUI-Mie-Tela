"""Resolve LoRA application at the checkpoint boundary, before worker configuration."""

from dataclasses import replace
from functools import lru_cache
import json
import logging
from pathlib import Path


logger = logging.getLogger(__name__)
_ROOTS = ("model.diffusion_model.", "")
_PROBE = "blocks.0.attn.qkv_proj"
_PROJECTIONS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")


def _dit_format(header):
    # Match Tela's H3 probe. A prequantized model can still have BF16 refiner weights.
    for root in _ROOTS:
        probe = root + _PROBE
        if probe + ".q_weight" in header:
            return "INT4"
        if probe + ".weight_scale_2" in header:
            types = [header[probe + suffix]["dtype"] for suffix in (".weight", ".weight_scale", ".weight_scale_2")]
            return "NVFP4" if types == ["U8", "F8_E4M3", "F32"] else "unknown"

    roots = [root for root in _ROOTS if root + _PROBE + ".weight" in header]
    if len(roots) != 1:
        return "unknown"
    # Only allow folding for a complete, homogeneous H3 DiT. Ignore token_refiner.
    dtype = header[roots[0] + _PROBE + ".weight"]["dtype"]
    if dtype not in ("I8", "BF16"):
        return "unknown"
    for block in range(50):
        for projection in _PROJECTIONS:
            stem = f"{roots[0]}blocks.{block}.{projection}"
            if stem + ".q_weight" in header or stem + ".weight_scale_2" in header:
                return "unknown"
            weight = header[stem + ".weight"]
            rows, cols = weight["shape"]
            if weight["dtype"] != dtype or rows <= 0 or cols <= 0:
                return "unknown"
            if dtype == "I8":
                scale = header[stem + ".weight_scale"]
                if scale["dtype"] != "F32" or scale["shape"] != [rows, 1]:
                    return "unknown"
            elif stem + ".weight_scale" in header or stem + ".comfy_quant" in header:
                return "unknown"
    return "INT8" if dtype == "I8" else "BF16"


@lru_cache(maxsize=64)
def _checkpoint_format(path, size, mtime_ns):
    # Cache only the result. Never keep a weight file open or load tensor data.
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= min(size - 8, 16 * 1024 * 1024):
            return "unknown"
        header = json.loads(stream.read(length))
    if not isinstance(header, dict):
        return "unknown"
    return _dit_format(header)


def _auto_mode(checkpoint):
    try:
        path = Path(checkpoint).resolve()
        stat = path.stat()
        quant = _checkpoint_format(path, stat.st_size, stat.st_mtime_ns)
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        logger.debug("[Mie-Tela] Unable to identify DiT format: %s", exc)
        quant = "unknown"
    return ("fold" if quant in ("INT8", "BF16") else "branch"), quant


def lora_arguments(checkpoint, loras):
    """Preserve manual entries and resolve each auto entry against this stage's model."""
    args = []
    automatic = None
    for lora in loras:
        if lora.mode == "auto":
            if automatic is None:
                automatic = _auto_mode(checkpoint)
            mode, quant = automatic
            logger.info("[Mie-Tela] LoRA %s: auto -> %s (DiT %s)", Path(lora.path).name, mode, quant)
            lora = replace(lora, mode=mode)
        args.append(lora.argument())
    return args
