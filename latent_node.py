"""A Pika Ref2VA render that can feed the native H3 latent upscaler."""

import json
import logging
import os
from pathlib import Path
import sys

import folder_paths
import numpy as np
import torch
from comfy import model_management
from comfy_api.latest import InputImpl, io

from .gpu_device import device_handoff, native_device
from .backend import (
    H3_FPS, LoRA, PreviewMedia, allocate_comfy_task_directory, executable_features, require_stage2_warmup,
    find_executable, find_h3_library,
    make_comfy_progress_callback, manual_runtime_identity, prepare_vram_for_subprocess, reference_frame_indices,
    run_output_process, runtime_root, tela_subprocess_env,
    spectral_wire_options, temporary_inputs, validate_guide_frames, validate_reference_inputs,
)
from .install import runtime_features
from .latent_worker import (
    NATIVE_TAEH3, NATIVE_TAEH3_AUTO, PIKA_KNOTS, PREVIEW_DEFAULTS, TAEH3_NAME, UPGRADE_TELA_HINT, uses_refine_modifiers,
)
from .lora_modes import lora_arguments
from .nodes import (
    AUDIO_VAE, ENCODER, MISSING_CHECKPOINT, VIDEO_VAE, TelaLoRAStack, TelaRuntimeNode, checkpoint_names,
    find_weight, ordered_reference_pictures, ref2va_inputs, reference_audio_samples, resolve_weight, save_reference,
)
from .refine_request import AUDIO_SHIFT, h3_audio_steps
from .residency import AUTOMATIC, try_resident_task


PIKA_REF2VA = "pika_h3_flex_ref2va_v1_bf16.safetensors"
logger = logging.getLogger(__name__)


class TelaPikaLatent(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaPikaLatent",
            display_name="Tela Pika Latent (Ref2VA) 🐑",
            category="Mie/Tela",
            is_deprecated=True,
            description="Render with the six-step Pika Ref2VA schedule and return the native H3 video latent and original audio.",
            inputs=[
                io.Combo.Input("checkpoint", options=checkpoint_names()),
                io.String.Input("prompt", multiline=True),
                io.Int.Input("width", default=480, min=32, max=4096, step=32),
                io.Int.Input("height", default=864, min=32, max=4096, step=32),
                io.Int.Input("frames", default=73, min=5, max=14400),
                io.Int.Input("seed", default=66, min=0, max=0xFFFFFFFFFFFFFFFF,
                             control_after_generate=True),
                io.Combo.Input("vram_budget", options=["auto", "6gb", "8gb", "12gb", "16gb"]),
                io.Image.Input("reference_image", optional=True, display_name="Picture 1"),
                io.Image.Input("reference_image_2", optional=True, display_name="Picture 2"),
                TelaLoRAStack.Input("lora_stack", optional=True,
                                   tooltip="Extra LoRAs appended after the fixed Pika LoRA."),
                *ref2va_inputs(),
            ],
            outputs=[io.Latent.Output("video_latent"), io.Audio.Output("audio"), io.Image.Output("preview_frames")],
        )

    @classmethod
    def execute(cls, checkpoint, prompt, width, height, frames, seed, vram_budget,
                reference_image=None, reference_image_2=None, reference_images=None,
                reference_video=None, reference_audio=None, lora_stack=None):
        if checkpoint == MISSING_CHECKPOINT or not prompt.strip():
            raise ValueError("Select a Ref2VA checkpoint and enter a prompt.")
        if width % 32 or height % 32 or frames < 5 or (frames - 5) % 17:
            raise ValueError("Use dimensions divisible by 32 and 17 × n + 5 frames.")
        images = [image for image in (reference_image, reference_image_2, *ordered_reference_pictures(reference_images))
                  if image is not None]
        validate_reference_inputs(
            "Ref2VA", primary_picture=False, extra_picture_count=len(images),
            guide=reference_video is not None, audio=reference_audio is not None,
        )
        loras = (LoRA(find_weight("loras", PIKA_REF2VA), 1.0), *(lora_stack or ()))
        return io.NodeOutput(*generate_latent(
            checkpoint, prompt, (width, height, frames), seed, vram_budget, "lcm", PIKA_KNOTS,
            loras, images, reference_video, reference_audio, preview=True,
        ))


def has_sound(video):
    import av

    with av.open(video.get_stream_source()) as container:
        return bool(container.streams.audio)


def guide_soundtrack(video):
    """Read the entire active audio range without retaining full-sized video frames."""
    model_management.throw_exception_if_processing_interrupted()
    if has_sound(video):
        return video.as_cropped(0, 0, 32, 32).get_components().audio
    return None


def decode_guide(video, frames, *, sound=True, whole_sound=False):
    """Decode a reference video only as far as H3 reads it. One second of 1080p takes over 0.5 GB.

    Tela and ComfyUI cut the pictures to the output length. Tela cuts the sound there too, ComfyUI does not.
    """
    model_management.throw_exception_if_processing_interrupted()
    seconds = frames / H3_FPS + 1
    if (type(video) is not InputImpl.VideoFromFile or not hasattr(video, "as_cropped")
            or video.get_duration() <= seconds):
        return video.get_components()
    start = video.as_trimmed(0.0, seconds, strict_duration=False).get_components()
    if round(len(start.images) * H3_FPS / float(start.frame_rate)) < frames:
        # A variable frame rate can leave too few frames at the start.
        return video.get_components()
    # ComfyUI skips the silence before and inside a soundtrack, so this part can hold less sound than the output needs.
    length = start.audio["waveform"].shape[-1] / start.audio["sample_rate"] if start.audio else 0
    if sound and (whole_sound or length < frames / H3_FPS) and has_sound(video):
        # The small crop decodes the file to its end without keeping the pictures.
        start.audio = video.as_cropped(0, 0, 32, 32).get_components().audio
    return start


def shrink_guide(frames, megapixels):
    """Shrink a guide to the size that Tela gives it in the first pass. Never enlarge it."""
    height, width = frames.shape[1:3]
    scale = (megapixels * 1024 * 1024 / (width * height)) ** .5
    size = [max(16, round(edge * scale / 16) * 16) for edge in (height, width)]
    if size[0] * size[1] >= height * width:
        return frames
    # In batches, because a second full-size copy of a long clip can take GBs.
    return torch.cat([torch.nn.functional.interpolate(batch[..., :3].movedim(-1, 1), size, mode="area").movedim(1, -1)
                      for batch in frames.split(16)])


def h3_frame_picks(components, frames):
    """Choose the frames of a clip at 24 fps, at most as many as the output has."""
    picks = reference_frame_indices(len(components.images), float(components.frame_rate))
    validate_guide_frames(len(picks))
    return picks[:frames]


def video_at_h3_fps(components, frames, megapixels=0.0):
    picks = h3_frame_picks(components, frames)
    images = components.images[:picks[-1] + 1]
    if megapixels:
        images = shrink_guide(images, megapixels)
    return images if components.frame_rate == H3_FPS else images[picks]


def save_guide(video, path, frames, *, sound=True):
    """Write the pictures of a reference video for Tela and return its sound."""
    components = decode_guide(video, frames, sound=sound)
    picks = h3_frame_picks(components, frames)
    rgb = np.empty((len(picks), *components.images.shape[1:3], 3), np.uint8)
    for start in range(0, len(picks), 16):  # Convert in small blocks. Whole float copies take several GB.
        block = components.images[picks[start:start + 16]][..., :3].detach().cpu().clamp(0, 1)
        rgb[start:start + len(block)] = (block * 255).byte().numpy()
    np.save(path, rgb, allow_pickle=False)
    return components.audio


def prepare_live_preview(executable, preview_file, preview_settings):
    """Share decoder setup and preview transport between H3 video and still renders."""
    preview = None
    preview_media = None
    settings = {**PREVIEW_DEFAULTS, **(preview_settings or {})}
    if preview_file is not None and settings["decoder"] in (NATIVE_TAEH3, NATIVE_TAEH3_AUTO):
        stat = executable.stat()
        identity = manual_runtime_identity(executable, stat.st_mtime_ns, stat.st_size)
        if "native_preview" not in runtime_features(*identity):
            raise ValueError("TAEH3 Native needs the Tela 0.5.22 preview interface.")
        path = next((p for name in ("taeh3_decoder_int8.safetensors", TAEH3_NAME)
                     if (p := folder_paths.get_full_path("vae_approx", name))), None)
        if not path:
            raise FileNotFoundError("TAEH3 Native needs taeh3_decoder_int8.safetensors or "
                                    "taeh3.safetensors in models/vae_approx.")
        settings["native_path"] = Path(path).as_posix()
    if preview_file is not None:
        try:
            from comfy.latent_formats import MiniMaxH3Video

            tiny_path = None
            if settings["decoder"] == TAEH3_NAME:
                tiny_path = folder_paths.get_full_path("vae_approx", TAEH3_NAME)
                if tiny_path is None:
                    logger.warning("Tela preview could not find %s in vae_approx; using Latent2RGB.", TAEH3_NAME)
            if tiny_path or settings["frames"] > 1:
                preview_media = PreviewMedia(settings, tiny_path)
                if preview_media.sender is None:
                    settings["frames"] = 1
            preview = {
                **settings,
                "path": str(preview_file), "factors": MiniMaxH3Video.latent_rgb_factors,
                "bias": MiniMaxH3Video.latent_rgb_factors_bias,
                "tiny_vae": bool(tiny_path and preview_media.sender),
            }
        except (ImportError, AttributeError):
            logger.warning("The MiniMax H3 color transform is unavailable. Rendering without live preview.")
            preview_file = None
    return settings, preview, preview_media


def gate_reblock_reuse(executable, window_settings):
    """Ask for an upgrade when Reblock Reuse is set to on or off and the runtime has no such option."""
    if (window_settings or {}).get("reblock_reuse") and "spark_reblock_reuse" not in executable_features(executable):
        raise ValueError(f"Reblock Reuse requires Tela v0.5.20 or newer. {UPGRADE_TELA_HINT}")


def worker_file(path, work):
    """A media file under a name that FFmpeg can open from the worker, which runs in `work`.

    Before v0.5.26, Tela garbles names outside ASCII for FFmpeg on Windows, and so for a ComfyUI in such a folder.
    """
    path = Path(path).resolve()
    return str(path) if str(path).isascii() else os.path.relpath(path, work.resolve())


def generate_latent(checkpoint, prompt, geometry, seed, vram_budget, sampler, knots, loras,
                    images, reference_video, reference_audio, first=None, last=None, *, preview=False,
                    video_shift=12.0, audio_mode="generate", text_encoder="auto", video_vae="auto", audio_vae="auto",
                    vae_tileshare=False, force_single_pass=False, spark=None, explicit_schedule=False,
                    audio_shift=AUDIO_SHIFT, audio_refs=(), more_guides=(), video_megapixels=0.0, live_preview=False,
                    preview_settings=None, window_settings=None, strict_runtime_options=False, pins=(), refmods=(),
                    residency_policy=AUTOMATIC, native_upscale=None, return_audio_latent=False, host_options=None,
                    cfg=1.0, negative_prompt="", include_guide_audio=True, keep_comfy_models=False, canvas=None, extend=None,
                    picture_megapixels=(), prompt_refs=(), prompt_guides=(), controlnet=None, gpu_device=None):
    executable = find_executable()
    if (prompt_refs or prompt_guides) and "prompt_refs" not in executable_features(executable):
        raise ValueError(f"Prompt Only references require Tela v0.5.20 or newer. {UPGRADE_TELA_HINT}")
    if native_upscale:
        features = executable_features(executable)
        require_stage2_warmup(native_upscale, features)
        if "native_upscale" not in features:
            raise ValueError("Native upscale requires a compatible Tela runtime (v0.5.20 or newer). "
                             "Use Update Tela in Tela Check Runtime, or update your external runtime.")
        if uses_refine_modifiers(native_upscale) and "latent_refine_modifiers" not in features:
            raise ValueError("Same-size refine, refine_steps and refine_sampler require Tela v0.5.26 or newer. "
                             "Use Update Tela → Import archive, or select a compatible local runtime.")
        # v0.5.20 drops the mask in the second pass without a word. The first version that keeps it brought RefVSR.
        if canvas is not None and "refvsr" not in features:
            raise ValueError(f"H3 Canvas with Native Upscale requires a mask and Tela v0.5.24 or newer. {UPGRADE_TELA_HINT}")
    if extend and "extend" not in executable_features(executable):
        raise ValueError(f"Tela Extend Settings requires Tela v0.5.22 or newer. {UPGRADE_TELA_HINT}")
    if any("anchor" in spec for spec in extend or ()) and "extend_latent" not in executable_features(executable):
        raise ValueError(f"A LATENT source in Tela Extend Settings requires Tela v0.6.1 or newer. {UPGRADE_TELA_HINT}")
    if controlnet and "controlnet" not in executable_features(executable):
        raise ValueError(f"Tela ControlNet Settings requires Tela v0.5.20 or newer. {UPGRADE_TELA_HINT}")
    gate_reblock_reuse(executable, window_settings)
    library = find_h3_library(executable)
    tokenizer = runtime_root(executable) / "assets" / "qwen2-tokenizer"
    if not (tokenizer / "vocab.json").is_file():
        raise FileNotFoundError("Tela latent generation requires the bundled tokenizer.")

    width, height, frames = geometry
    with temporary_inputs("mie-tela-input-") as work:
        if canvas is not None:
            host_options = {**(host_options or {}), **canvas.options(work)}
        references = [
            save_reference(image, work / f"reference-{index}.png")
            for index, image in enumerate(images, start=1)
        ]
        media = {}
        if extend:
            media["extend"] = [{"clip": worker_file(spec["clip"], work),
                                **{key: spec[key] for key in ("frames", "at", "include_audio", "soft", "anchor") if key in spec}}
                               for spec in extend]
        if controlnet:
            media.update(controlnet_model=str(Path(controlnet["model"]).resolve()),
                         control=worker_file(controlnet["control"], work),
                         controlnet={key: controlnet[key] for key in ("strength", "start", "end")})
        if any(picture_megapixels):
            media["reference_megapixels"] = picture_megapixels
        if prompt_refs or prompt_guides:
            media["prompt_refs"] = ",".join([*(f"s{index}" for index in prompt_refs),
                                             *(f"g{index}" for index in prompt_guides)])
        if cfg != 1.0:
            media["cfg"] = cfg
        if negative_prompt:
            media["negative_prompt"] = negative_prompt
        guide_audio = None
        if reference_video is not None:
            guide = work / "guide.npy"
            soundtrack = save_guide(reference_video, guide, frames, sound=include_guide_audio)
            media.update(guide=str(guide), guide_fps=H3_FPS)
            if video_megapixels:
                media["guide_megapixels"] = video_megapixels
            if include_guide_audio:
                guide_audio = soundtrack
        for key, audio in (("guide_sound", guide_audio), ("sound", reference_audio)):
            if audio is not None:
                sound = work / f"{key}.npy"
                np.save(sound, reference_audio_samples(audio).numpy(), allow_pickle=False)
                media.update({key: str(sound), f"{key}_rate": audio["sample_rate"]})
        if more_guides:
            media["more_guides"] = []
            for index, video in enumerate(more_guides, start=2):
                guide = work / f"guide-{index}.npy"
                soundtrack = save_guide(video, guide, frames, sound=include_guide_audio)
                item = {"guide": str(guide)}
                if include_guide_audio and soundtrack is not None:
                    sound = work / f"guide-{index}-sound.npy"
                    np.save(sound, reference_audio_samples(soundtrack).numpy(), allow_pickle=False)
                    item.update(guide_sound=str(sound), guide_sound_rate=soundtrack["sample_rate"])
                media["more_guides"].append(item)
        if audio_refs:
            media["audio_refs"] = []
            for index, audio in enumerate(audio_refs, start=1):
                sound = work / f"audio-reference-{index}.npy"
                np.save(sound, reference_audio_samples(audio).numpy(), allow_pickle=False)
                media["audio_refs"].append({"path": str(sound), "rate": audio["sample_rate"]})
        # Keep tela.log in ComfyUI's temp folder for post-run inspection and failed renders.
        output_dir = allocate_comfy_task_directory("mie-tela-latent-")
        output = output_dir / "tela.npz"
        progress_file = output_dir / "progress.json"
        preview_file = work / "preview.json" if live_preview else None
        settings, preview_config, preview_media = prepare_live_preview(executable, preview_file, preview_settings)
        if preview_config:
            media["live_preview"] = preview_config
        else:
            preview_file = None
        config = work / "render.json"
        # Tela uses these paths both in its filesystem API and as FFmpeg arguments.
        first_frame = save_reference(first, work / "first.png")
        last_frame = save_reference(last, work / "last.png")
        checkpoint_path = Path(folder_paths.get_full_path_or_raise("diffusion_models", checkpoint)).resolve()
        handoff = dict(vram_budget=vram_budget, keep_comfy_models=keep_comfy_models, **device_handoff(gpu_device))
        config.write_text(json.dumps({
            **native_device(handoff),
            "library": str(library),
            "tokenizer": str(tokenizer),
            "checkpoint": str(checkpoint_path),
            "text_encoder": str(resolve_weight("text_encoders", text_encoder, ENCODER)),
            "video_vae": str(resolve_weight("vae", video_vae, VIDEO_VAE)),
            "audio_vae": str(resolve_weight("vae", audio_vae, AUDIO_VAE)),
            "sampler": sampler, "knots": knots, "explicit_schedule": explicit_schedule,
            "pixel_canvas": canvas is not None,
            "loras": lora_arguments(checkpoint_path, loras),
            "shift": f"{video_shift:g}/{audio_shift:g}", "audio_mode": audio_mode,
            "first_frame": first_frame.name if first_frame else None,
            "last_frame": last_frame.name if last_frame else None,
            "references": [str(path) for path in references],
            "prompt": prompt, "width": width, "height": height, "frames": frames,
            "seed": seed, "vram_budget": vram_budget, "preview": preview,
            "host_options": spectral_wire_options(host_options, executable),
            "vae_tileshare": vae_tileshare,
            "force_single_pass": force_single_pass,
            "window_settings": window_settings,
            "native_upscale": native_upscale,
            # Forced tracks and partial locks can splice PCM after latent decoding.
            "return_audio_steps": h3_audio_steps(frames) if return_audio_latent and audio_mode == "generate" else 0,
            "strict_runtime_options": strict_runtime_options,
            "pins": list(pins),
            "refmods": [str(item) if isinstance(item, (str, Path)) else item.argument(work, i)
                        for i, item in enumerate(refmods)],
            "spark": spark,
            "progress_file": str(progress_file),
            **media,
        }), encoding="utf-8")
        worker = Path(__file__).resolve().with_name("latent_worker.py")
        try:
            description = "a native H3 latent with Force Single Pass enabled" if force_single_pass else "a native H3 latent"
            progress = dict(progress_file=progress_file, preview_file=preview_file,
                            on_progress=make_comfy_progress_callback(settings["size"] != PREVIEW_DEFAULTS["size"]),
                            on_media=preview_media.show if preview_media else None)
            if not try_resident_task(executable, library, config, output, model_management, description,
                                     residency_policy=residency_policy, **handoff, **progress):
                prepare_vram_for_subprocess(model_management, **handoff)
                run_output_process(
                    [sys.executable, str(worker), str(config), str(output)], output,
                    model_management.throw_exception_if_processing_interrupted, description,
                    env=tela_subprocess_env(executable, library=library), cwd=work, **progress,
                )
            with np.load(output, allow_pickle=False) as data:
                latent = {} if canvas is not None else {"samples": torch.from_numpy(data["latent"]).unsqueeze(0)}
                if "audio_latent" in data:
                    latent["generated_audio"] = torch.from_numpy(data["audio_latent"]).unsqueeze(0)
                audio = {
                    "waveform": torch.from_numpy(data["audio"]).transpose(0, 1).unsqueeze(0).contiguous(),
                    "sample_rate": int(data["audio_rate"]),
                }
                if canvas is not None:
                    preview_frames = read_canvas_rgb(output.with_suffix(".rgb"), canvas, data["size"].tolist())
                else:
                    preview_frames = torch.from_numpy(data["frames"]).float().div_(255) if preview else None
            return latent, audio, preview_frames
        finally:
            if preview_media is not None:
                preview_media.close()
            output.unlink(missing_ok=True)
            if canvas is not None:
                output.with_suffix(".rgb").unlink(missing_ok=True)
            progress_file.unlink(missing_ok=True)


def read_canvas_rgb(path, canvas, size):
    width, height, frames = size
    frame_bytes = height * width * 3
    if path.stat().st_size != frames * frame_bytes:
        raise RuntimeError("Incomplete H3 Canvas RGB frame buffer.")
    images = torch.empty((canvas.valid, height, width, 3), dtype=torch.float32)
    with path.open("rb") as stream:
        for frame in images:
            model_management.throw_exception_if_processing_interrupted()
            raw = np.fromfile(stream, dtype=np.uint8, count=frame_bytes)
            frame.copy_(torch.from_numpy(raw.reshape(height, width, 3))).div_(255)
    return images
