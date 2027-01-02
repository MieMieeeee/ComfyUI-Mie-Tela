"""MAGI-2 uses its own clock, prompt and codecs. Hand off one complete CLI job."""
from io import BytesIO
import logging
import math
from pathlib import Path
import time

import folder_paths
from comfy_api.latest import io

from .backend import PreviewMedia, allocate_comfy_task_directory, executable_features, find_executable, temporary_inputs
from .cli_media import SELECT, cli_handoff, pictures_input, run_cli, runtime_args, video_output, write_pictures, write_prompt
from .nodes import TelaLoRAStack, TelaRuntimeNode, save_reference, seed_input
from .latent_worker import PREVIEW_DEFAULTS, encode_preview
from .sampler_node import effective_vram_budget
from .sampler_v2 import TelaOptions, settings_schema

MODELS = "MieTelaMagi2Options"
RESOLUTIONS = ["540p", "720p"]
RATIOS = ["16:9", "9:16", "4:3", "3:4", "1:1", "21:9"]
SOLVERS = ["euler", "unipc", "res_2s", "dpmpp_2m"]
RATES = ["25", "12.5"]
INDEX = ".safetensors.index.json"


def register_magi_paths():
    # Use separate cached lists so JSON companions never enter standard loader menus.
    for name, source in (("mie_magi_dit", "diffusion_models"), ("mie_magi_text", "text_encoders")):
        folder_paths.folder_names_and_paths[name] = (
            folder_paths.get_folder_paths(source), {".safetensors", ".gguf", ".json"})


def selector(name, title, *, indices=False):
    from .nodes import TELA_MODEL_FIELDS

    files = folder_paths.get_filename_list(TELA_MODEL_FIELDS[MODELS][name])
    if name == "tokenizer":
        files = [f for f in files if f.lower().endswith(".json")]
    elif indices:
        files = [f for f in files if not f.lower().endswith(".json") or f.lower().endswith(INDEX)]
    else:
        files = [f for f in files if not f.lower().endswith(".json")]
    return io.Combo.Input(name, display_name=title, options=[SELECT, *files], default=SELECT,
                          tooltip="For sharded weights select model.safetensors.index.json, not a shard. "
                                  "分片模型请选择索引文件，插件会传入整个目录。" if indices else None)


def model_args(models):
    from .nodes import TELA_MODEL_FIELDS

    args = []
    for name, category in TELA_MODEL_FIELDS[MODELS].items():
        filename = models.get(name)
        if not filename or filename == SELECT:
            raise ValueError(f"Choose {name} in Tela MAGI-2 Options.")
        # Keep the logical parent of a symlinked HF index, not the blobs directory.
        path = Path(folder_paths.get_full_path_or_raise(category, filename)).absolute()
        if name in ("checkpoint", "text_encoder") and filename.lower().endswith(INDEX):
            path = path.parent
        args.extend(["--" + name.replace("_", "-"), str(path)])
        if name == "checkpoint" and path.is_dir() and (path / "config.json").is_file():
            args.extend(["--dit-config", str(path / "config.json")])
    for lora in models.get("lora_stack") or ():
        spec = f"{lora.path}:{lora.strength:g}" if lora.mode == "auto" else lora.argument()
        args.extend(["--lora", spec])
    return args


class TelaMagi2Options(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return settings_schema(MODELS, "Tela MAGI-2 Options", [
            selector("checkpoint", "MAGI-2 Model / Index", indices=True),
            selector("text_encoder", "Qwen3.5 / Index", indices=True),
            selector("tokenizer", "Qwen3.5 Tokenizer"),
            selector("video_vae", "Wan 2.2 Video VAE"),
            selector("turbo_vae", "Turbo-VAED"),
            selector("audio_vae", "EAR-VAE 44.1 kHz"),
            selector("audio_latent_stats", "Audio Latent Stats"),
            TelaLoRAStack.Input("lora_stack", optional=True),
        ], description="Tela v0.6.4+. Select audio_latent_stats.safetensors from diffusion_models "
                       "and tokenizer.json from text_encoders. Chain Tela Runtime Settings for memory and GPU controls.")

    @classmethod
    def execute(cls, options=None, **models):
        return io.NodeOutput({**(options or {}), "media": (MODELS, models)})


def sampling_args(resolution, aspect_ratio, fps, seconds, sampler, steps, seed, shift, audio_shift, tier1):
    for key, value, choices in (("resolution", resolution, RESOLUTIONS), ("aspect_ratio", aspect_ratio, RATIOS),
                                ("fps", fps, RATES), ("sampler", sampler, SOLVERS),
                                ("tier1", tier1, ["default", "on", "off"])):
        if value not in choices:
            raise ValueError(f"Choose {key} from {choices}.")
    for key, number in (("seconds", seconds), ("shift", shift), ("audio_shift", audio_shift)):
        if type(number) not in (float, int) or not math.isfinite(number) or number <= 0:
            raise ValueError(f"{key} must be positive and finite.")
    if type(steps) is not int or steps < 1:
        raise ValueError("Steps must be a positive integer.")
    args = ["--resolution", resolution, "--aspect-ratio", aspect_ratio, "--fps", fps,
            "--seconds", str(seconds), "--sampler", sampler, "--steps", str(steps),
            "--seed", str(seed), "--shift", str(shift), "--audio-shift", str(audio_shift)]
    if tier1 != "default":
        args.extend(["--tier1", tier1])
    return args


def preview_callback(path, settings):
    """Snapshot the step MP4 before decoding so Windows can replace it during playback."""
    import av

    sender = PreviewMedia(settings).sender
    opts = {k: settings.get("preview_" + k, v) for k, v in PREVIEW_DEFAULTS.items()}
    previous, next_read = None, 0

    def poll(final=False):
        nonlocal previous, next_read
        if not sender or (not final and time.monotonic() < next_read):
            return
        next_read = time.monotonic() + opts["interval"]
        try:
            stat = path.stat()
            key = stat.st_mtime_ns, stat.st_size
            if not stat.st_size or key == previous:
                return
            with av.open(BytesIO(path.read_bytes())) as clip:
                count = max(1, clip.streams.video[0].frames)
                n = min(count, opts["frames"])
                indices = {count // 2} if n == 1 else {round(i * (count - 1) / (n - 1)) for i in range(n)}
                images = []
                for i, frame in enumerate(clip.decode(video=0)):
                    if i in indices:
                        image = frame.to_image()
                        image.thumbnail((opts["size"], opts["size"]))
                        images.append(image)
                    if len(images) == n:
                        break
            if images:
                sender(encode_preview(images, opts["fps"]), "image/webp" if len(images) > 1 else "image/jpeg")
                previous = key
        except FileNotFoundError:
            pass
        except (OSError, ValueError, IndexError, av.error.FFmpegError) as exc:
            # A partially written step can be retried. Never discard a completed render for a preview.
            if final:
                logging.getLogger(__name__).warning("Could not read MAGI-2 preview: %s", exc)

    return poll


class TelaMagi2Video(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaMagi2Video", display_name="Tela MAGI-2 Video 🐑", category="Mie/Tela",
            description="Tela v0.6.4+. Generate a VIDEO with sound. Connect MAGI-2 Options. "
                        "Use first_frame for animation or Reference Pictures for visual conditioning.",
            inputs=[
                TelaOptions.Input("options"),
                io.String.Input("prompt", multiline=True, default="", tooltip="MAGI-2 prompt, including structured JSON."),
                io.Combo.Input("resolution", options=RESOLUTIONS, default="540p"),
                io.Combo.Input("aspect_ratio", display_name="Aspect Ratio", options=RATIOS, default="16:9"),
                io.Combo.Input("fps", display_name="FPS", options=RATES, default="25"),
                io.Float.Input("seconds", default=5.0, min=0.1, step=0.1),
                io.Combo.Input("sampler", options=SOLVERS, default="euler"),
                io.Int.Input("steps", default=16, min=1, max=1000),
                seed_input(),
                io.Float.Input("shift", display_name="Video Shift", default=7.0, min=0.01, step=0.1, advanced=True),
                io.Float.Input("audio_shift", display_name="Audio Shift", default=3.0, min=0.01, step=0.1, advanced=True),
                io.Combo.Input("tier1", display_name="Tier 1 Host RAM", options=["default", "on", "off"],
                               default="default", advanced=True, tooltip="Enable pinned host memory for streaming."),
                io.Image.Input("first_frame", optional=True),
                io.Image.Input("last_frame", optional=True),
                pictures_input(),
            ], outputs=[io.Video.Output("video")])

    @classmethod
    def execute(cls, options, prompt, resolution, aspect_ratio, fps, seconds, sampler, steps, seed,
                shift=7.0, audio_shift=3.0, tier1="default", first_frame=None, last_frame=None, reference_images=None):
        settings = dict(options)
        kind, models = settings.pop("media", (None, None))
        if kind != MODELS:
            raise ValueError("Connect Tela MAGI-2 Options to Tela MAGI-2 Video.")
        if "magi2" not in executable_features(find_executable()):
            raise ValueError("MAGI-2 requires Tela v0.6.4 or later. Use Tela Check Runtime → Update Tela.")
        args = model_args(models)
        args.extend(sampling_args(resolution, aspect_ratio, fps, seconds, sampler, steps, seed, shift, audio_shift, tier1))
        budget = effective_vram_budget(settings.pop("vram_budget", "auto"), settings.pop("custom_vram_budget", ""))
        args.extend(["--vram-budget", budget])
        task = allocate_comfy_task_directory("mie-tela-magi2-")
        with temporary_inputs("inputs-", parent=task) as work:
            args.extend(["--prompt", write_prompt(work, prompt)])
            for key, image in (("first-frame", first_frame), ("last-frame", last_frame)):
                if image is not None:
                    args.extend(["--" + key, str(save_reference(image, work / (key + ".png")))])
            for path in write_pictures(reference_images, work):
                args.extend(["--ref", str(path)])
            poll = None
            if settings.pop("live_preview", False):
                preview = work / "preview.mp4"
                args.extend(["--preview-out", str(preview)])
                poll = preview_callback(preview, settings)
            args.extend(runtime_args(settings, magi2=True, work=work, frames=round(float(fps) * seconds)))
            output = run_cli(task, args, "magi2.mp4", poll_preview=poll, **cli_handoff(settings, budget))
        return video_output(output)
