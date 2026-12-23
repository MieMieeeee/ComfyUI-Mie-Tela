"""The Tela options behind Tela Tuning Settings: attention plan, precision and reference tokens.

Every control defaults to "default", which sends nothing, so Tela keeps its own defaults. tuning_values()
checks the modes and the types in the settings node; the option builders only convert. Tela checks the numbers,
the GPU, the LoRAs and the window plan.
"""

from .backend import find_executable, manual_runtime_identity
from .latent_worker import UPGRADE_TELA_HINT

CUDA_GRAPH_MODES = ("default", "auto", "on", "off")
QKV_CHUNK_MODES = ("default", "auto", "off", "Custom")
QKV_CHUNK_STEP = 64
QKV_CHUNK_DEFAULT_ROWS = 4096
QKV_CHUNK_MAX_ROWS = 65536
SPARK_TUNING_MODES = ("default", "Custom")
SPARK_DEFAULTS = {"topk": 0.2, "warmup": 0.2, "min_rows": 12288}
SPARK_MAX_MIN_ROWS = 1048576
REUSE_MODES = ("default", "on", "off")
REUSE_SCHEDULES = ("default", "adaptive", "flat")
H3_BLOCK_COUNT = 50
REUSE_MAX_ANCHOR = 63
ATTENTION_PRECISIONS = ("default", "fp8", "int8", "fp4")
DECODER_PRECISIONS = ("default", "int8", "int8:bf16", "int4", "fp16")
TEXT_QUANTS = ("default", "auto", "int8", "int4", "w4a8", "w4a16", "nvfp4", "nvfp4a8", "bf16")
REF_TOKEN_MODES = ("default", "full", "codec", "pcrg")
REF_TOKEN_DEFAULTS = {"drop": 0.7, "sigma": 0.4}
REF_CACHE_MODES = ("default", "off", "auto", "dna")
TUNING_KEYS = ("cuda_graph", "qkv_chunk", "spark_tuning", "reuse", "attention_precision", "decoder_precision",
               "text_quant")
REFERENCE_KEYS = ("ref_tokens", "ref_cache")
TUNING_LABELS = {
    "cuda_graph": "CUDA Graph", "qkv_chunk": "QKV Chunk", "spark_tuning": "Spark Tuning", "reuse": "Block Reuse",
    "attention_precision": "Attention Precision", "decoder_precision": "Video Decoder Precision",
    "text_quant": "Text Encoder Precision", "ref_tokens": "Reference Tokens", "ref_cache": "Reference Cache",
}


def _choice(name, value, choices):
    if value not in choices:
        raise ValueError(f"{TUNING_LABELS[name]} must be one of {', '.join(choices)}, got {value!r}.")
    return value


def _mode(name, value, modes):
    """The selected mode of a DynamicCombo control and its child values; a bare string is a mode without children."""
    children = value if isinstance(value, dict) else {name: value}
    return _choice(name, children.get(name), modes), children


def _number(label, value, kind):
    if type(value) not in ((int,) if kind is int else (int, float)):
        raise ValueError(f"{label} must be {'an integer' if kind is int else 'a number'}, got {value!r}.")
    return kind(value)


def qkv_chunk_value(value):
    """default, auto, off or the row count of the QKV Chunk control."""
    mode, children = _mode("qkv_chunk", value, QKV_CHUNK_MODES)
    return _number("QKV Chunk Rows", children.get("rows"), int) if mode == "Custom" else mode


def spark_tuning_value(value):
    """None for default, else the topk, warmup and min_rows of the Spark Tuning control."""
    mode, children = _mode("spark_tuning", value, SPARK_TUNING_MODES)
    if mode == "default":
        return None
    values = {**SPARK_DEFAULTS, **children}
    return {"topk": _number("Spark Top-K", values["topk"], float),
            "warmup": _number("Spark Warmup", values["warmup"], float),
            "min_rows": _number("Spark Min Rows", values["min_rows"], int)}


def reuse_value(value):
    """None for default, else {"mode": "off"} or {"mode": "on", "blocks", "anchor", "schedule"}."""
    mode, children = _mode("reuse", value, REUSE_MODES)
    if mode != "on":
        return None if mode == "default" else {"mode": mode}
    schedule = children.get("schedule", "default")
    if schedule not in REUSE_SCHEDULES:
        raise ValueError(f"Reuse Schedule must be one of {', '.join(REUSE_SCHEDULES)}, got {schedule!r}.")
    return {"mode": mode, "blocks": _number("Reuse Blocks", children.get("blocks", 0), int),
            "anchor": _number("Reuse Anchor Step", children.get("anchor", 0), int),
            "schedule": schedule}


def ref_tokens_value(value):
    """None for default, else {"mode": full|codec|pcrg[, "drop"[, "sigma"]]}."""
    mode, children = _mode("ref_tokens", value, REF_TOKEN_MODES)
    if mode in ("default", "full"):
        return None if mode == "default" else {"mode": mode}
    tokens = {"mode": mode, "drop": _number("Reference Tokens Drop",
                                            children.get(f"{mode}_drop", REF_TOKEN_DEFAULTS["drop"]), float)}
    if mode == "pcrg":
        tokens["sigma"] = _number("Reference Tokens Sigma", children.get("pcrg_sigma", REF_TOKEN_DEFAULTS["sigma"]), float)
    return tokens


def tuning_values(settings):
    """The validated controls for the options chain; absent controls stay absent."""
    values = {}
    for name, choices in (("cuda_graph", CUDA_GRAPH_MODES), ("attention_precision", ATTENTION_PRECISIONS),
                          ("decoder_precision", DECODER_PRECISIONS), ("text_quant", TEXT_QUANTS),
                          ("ref_cache", REF_CACHE_MODES)):
        if name in settings:
            values[name] = _choice(name, settings[name], choices)
    for name, resolve in (("qkv_chunk", qkv_chunk_value), ("spark_tuning", spark_tuning_value),
                          ("reuse", reuse_value), ("ref_tokens", ref_tokens_value)):
        if name in settings:
            values[name] = resolve(settings[name])
    return values


def gate_decoder_precision():
    """Before ABI 5, a decoder precision silently replaced the selected Video VAE with Tela's preset file."""
    executable = find_executable()
    stat = executable.stat()
    _, abi = manual_runtime_identity(executable, stat.st_mtime_ns, stat.st_size)
    if abi < 5:
        raise ValueError(f"Video Decoder Precision requires Tela v0.5.8 or newer. {UPGRADE_TELA_HINT}")


def tuning_options(*, cuda_graph="default", qkv_chunk="default", spark_tuning=None, reuse=None,
                   attention_precision="default", decoder_precision="default", text_quant="default"):
    """Tela options for the plan and precision controls; a list value repeats its key (quant=...)."""
    options = {}
    if cuda_graph != "default":
        options["cuda-graph"] = cuda_graph
    if qkv_chunk != "default":
        options["qkv-chunk"] = str(qkv_chunk)
    if spark_tuning:
        options["spark-topk"] = f"{spark_tuning['topk']:g}"
        options["spark-warmup"] = f"{spark_tuning['warmup']:g}"
        options["spark-min-rows"] = str(spark_tuning["min_rows"])
    if reuse:
        # In this order: reuse= and reuse-blocks= both reset the schedule in Tela.
        options["reuse"] = reuse["mode"]
        if reuse.get("blocks"):
            options["reuse-blocks"] = str(reuse["blocks"])
        if reuse.get("anchor"):
            options["reuse-anchor"] = str(reuse["anchor"])
        if reuse.get("schedule", "default") != "default":
            options["reuse-schedule"] = reuse["schedule"]
    if decoder_precision != "default":
        gate_decoder_precision()
    quant = [f"{part}={value}" for part, value in
             (("attn", attention_precision), ("vae-video-dec", decoder_precision), ("text", text_quant))
             if value != "default"]
    if quant:
        options["quant"] = quant
    return options


def reference_token_options(ref_tokens=None, ref_cache="default"):
    """ref-tokens=<mode>[:drop[:sigma]] and ref-cache=."""
    options = {}
    if ref_tokens:
        numbers = (f"{ref_tokens[key]:g}" for key in ("drop", "sigma") if key in ref_tokens)
        options["ref-tokens"] = ":".join((ref_tokens["mode"], *numbers))
    if ref_cache != "default":
        options["ref-cache"] = ref_cache
    return options
