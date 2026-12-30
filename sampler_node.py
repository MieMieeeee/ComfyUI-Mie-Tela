"""A shared ComfyUI interface for Tela H3 generation and refinement."""

from collections.abc import Mapping
from fractions import Fraction
import logging
from numbers import Integral
from pathlib import Path
import re

import comfy.sd
import comfy.utils
import folder_paths
import torch
from comfy_api.latest import InputImpl, Types, io
from comfy_execution.graph_utils import ExecutionBlocker

from .backend import (
    H3_FPS, executable_features, find_executable, lock_audio, manual_runtime_identity, require_prefix_noise, sampler_generation_audio,
    validate_reference_inputs,
)
from .install import runtime_features
from .latent_node import decode_guide, generate_latent, guide_soundtrack, video_at_h3_fps
from .nodes import (
    AUDIO_VAE, ENCODER, MISSING_CHECKPOINT, TelaLoRAStack, TelaRuntimeNode, checkpoint_names,
    ordered_reference_numbers, ordered_reference_pictures, ref2va_inputs, resolve_weight,
)
from .persona_pack import named_pack
from .refine_node import refine_latent
from .residency import AUTOMATIC, POLICIES, normalize_residency
from .runtime_tuning import reference_token_options, tuning_options
from .latent_worker import PREVIEW_DECODERS, PREVIEW_DEFAULTS, PREVIEW_TOOLTIP, UPGRADE_TELA_HINT, option_items
from .refine_request import (
    AUDIO_SHIFT, align_audio_latent, fit_audio_to_frames, sampling_profile, silent_audio,
    matches_audio_grid, require_h3, split_latents, temporal_noise_mask, video_geometry,
)


CONDITION_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
logger = logging.getLogger(__name__)
SELECT_ENCODER = "(select a text encoder file)"
SELECT_VAE = "(select a VAE file)"
ATTENTION_MODES = {"default": None, "dense": "off", "spark": "on"}
BASE_VRAM_BUDGETS = ["auto", "6gb", "8gb", "12gb", "16gb"]
SAMPLER_OVERRIDES = ("euler", "lcm", "res_multistep")


def effective_vram_budget(budget, custom):
    custom = custom.strip().lower()
    if not custom:
        return budget
    return _memory_size(custom, "VRAM")


def _memory_size(custom, label):
    match = re.fullmatch(r"([0-9]{1,7})(mb|mib|gb|gib)", custom)
    if match:
        amount = int(match[1])
        unit = "mb" if match[2].startswith("m") else "gb"
        if 0 < amount <= (1024 * 1024 if unit == "mb" else 1024):
            return f"{amount}{unit}"
    raise ValueError(f"Enter a positive custom Tela {label} budget such as 7230mb or 24gb, up to 1024 GiB.")


def parse_gpu_limit(value):
    if type(value) is int:
        value = str(value)
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        if re.fullmatch(r"(?:[1-9][0-9]|100)%?", value):
            return int(value.removesuffix("%"))
    raise ValueError("GPU Limit must be blank or an integer from 10 to 100, e.g. 60 or 60%.")


def host_memory_options(preload_codecs, ram_budget, strict_fastpath="default", one_shot="default"):
    # Omit defaults so old workflows still respect the runtime's environment.
    if preload_codecs not in ("default", "on", "off"):
        raise ValueError("Preload Codecs must be default, on or off.")
    options = {}
    if preload_codecs != "default":
        options["preload-codecs"] = preload_codecs
    if strict_fastpath not in ("default", "on", "off"):
        raise ValueError("Strict Fastpath must be default, on or off.")
    if strict_fastpath != "default":
        options["strict-fastpath"] = strict_fastpath
    if one_shot not in ("default", "on", "off"):
        raise ValueError("One Shot must be default, on or off.")
    if one_shot != "default":
        options["one-shot"] = one_shot
    budget = ram_budget.strip().lower()
    if budget and budget != "auto":
        options["ram-budget"] = _memory_size(budget, "RAM")
        executable = find_executable()
        stat = executable.stat()
        version, abi = manual_runtime_identity(executable, stat.st_mtime_ns, stat.st_size)
        if "ram_budget" not in runtime_features(version, abi):
            raise ValueError(f"Custom RAM Budget requires Tela v0.5.16 or newer. {UPGRADE_TELA_HINT}")
    return options


def ordered_reference_audio(original, additional):
    clips = (original, *ordered_reference_pictures(additional))
    return tuple(clip for clip in clips if clip is not None)


def load_vae(selection, default_filename, cache=None):
    resolved = resolve_weight("vae", selection, default_filename)
    key = str(resolved)
    if cache is not None and key in cache:
        return cache[key]
    try:
        weights, metadata = comfy.utils.load_torch_file(key, return_metadata=True)
        vae = comfy.sd.VAE(sd=weights, metadata=metadata)
        vae.throw_exception_if_invalid()
    except Exception as error:
        if "int8" in resolved.name.lower() or "convrot" in resolved.name.lower():
            raise ValueError(
                f"ComfyUI cannot load quantized Tela Video VAE '{resolved.name}' directly. "
                f"Select an FP16 H3 Video VAE (such as {CONDITION_VIDEO_VAE}) when refining or decoding latents."
            ) from error
        raise
    if cache is not None:
        cache[key] = vae
    return vae


def sampler_outputs(latent, audio, video_vae, *, return_images, images=None, vae_cache=None,
                    audio_vae=None, audio_latent=None, decode_images=True):
    if not return_images:
        return io.NodeOutput(latent, audio)
    if images is None and decode_images:
        vae = load_vae(video_vae, CONDITION_VIDEO_VAE, cache=vae_cache)
        images = vae.decode(latent["samples"])
        if images.ndim == 5:
            images = images.flatten(0, 1)
    # Cache every output so connecting AV Latent later can reuse the same sample.
    try:
        av_latent = make_av_latent(latent, audio, audio_vae, audio_latent, vae_cache)
    except Exception as error:
        av_latent = ExecutionBlocker(f"Tela could not produce AV Latent with the selected Audio VAE: {error}")
    return io.NodeOutput(latent, audio, images, av_latent)


def trim_decoded_audio(audio, frames):
    """Like Tela, crop the last decoded tick without stretching short clips."""
    limit = round(frames * audio["sample_rate"] / H3_FPS)
    if audio["waveform"].shape[-1] <= limit:
        return audio
    return {**audio, "waveform": audio["waveform"][..., :limit].contiguous()}


def make_av_latent(latent, audio, audio_vae, audio_latent, vae_cache):
    from comfy.nested_tensor import NestedTensor

    video = latent["samples"]
    _, _, frames = video_geometry(video)
    if audio_latent is None or not audio_latent.shape[-1]:
        from comfy_extras.nodes_audio import VAEEncodeAudio

        wave = audio if audio is not None and audio["waveform"].numel() else silent_audio(frames)
        logger.info("[Mie-Tela] Encoding %s for AV Latent with ComfyUI Audio VAE %s",
                    "PCM" if wave is audio else "silence", audio_vae or AUDIO_VAE)
        vae = load_vae(audio_vae, AUDIO_VAE, cache=vae_cache)
        audio_latent = VAEEncodeAudio.execute(vae, fit_audio_to_frames(wave, frames)).args[0]["samples"]
        if audio_latent.ndim != 4 or audio_latent.shape[:3] != (1, 32, 2):
            raise ValueError("Select a MiniMax H3 Audio VAE.")
        audio_latent = align_audio_latent(audio_latent, frames)
    elif not matches_audio_grid(audio_latent, frames):
        audio_latent = align_audio_latent(audio_latent, frames)
    samples = NestedTensor((video, audio_latent))
    return {**latent, "samples": samples}


class ReplayVideos(Mapping):
    """ComfyUI iterates ref_videos.items() once, encoding each clip before reading the next."""

    def __init__(self, sources, frames, megapixels):
        self.sources = sources
        self.frames = frames
        self.megapixels = megapixels

    def __len__(self):
        return len(self.sources)

    def __iter__(self):
        return iter(self.sources)

    def __getitem__(self, key):
        source = self.sources[key]
        if isinstance(source, torch.Tensor):
            return source
        components = decode_guide(source, self.frames, sound=False)
        return video_at_h3_fps(components, self.frames, self.megapixels[key])


def replay_guides(guides, frames, megapixels, include_audio):
    """megapixels is one area for all guides or a list with one per guide."""
    areas = megapixels if isinstance(megapixels, list) else [megapixels] * len(guides)
    videos, sounds = {}, {}
    lazy = False
    for i, (video, area) in enumerate(zip(guides, areas)):
        name = f"ref_video_{i}"
        if (len(guides) > 1 and type(video) is InputImpl.VideoFromFile
                and (not include_audio or hasattr(video, "as_cropped"))):
            # A 24 fps slice keeps its entire decoded buffer alive. Defer file-backed
            # frames until the conditioner needs them. Audio must be available up front
            # to select the audio VAE, including when only the last guide has sound.
            videos[name] = video
            lazy = True
            audio = guide_soundtrack(video) if include_audio else None
        else:
            components = decode_guide(video, frames, sound=include_audio, whole_sound=True)
            videos[name] = video_at_h3_fps(components, frames, area)
            audio = components.audio if include_audio else None
            del components
        if audio is not None:
            sounds[f"ref_video_audio_{i}"] = audio
    return (ReplayVideos(videos, frames, dict(zip(videos, areas))) if lazy else videos), sounds


def encode_conditions(mode, geometry, prompt, first, last, pictures, guide, sound, *,
                      text_encoder, video_vae, audio_vae, vae_cache=None, audio_references=(),
                      include_guide_audio=None, plato_key=None, more_guides=(), video_megapixels=0.0):
    (conditioner,) = require_h3("comfy_extras.nodes_minimax_h3",
                                "MiniMaxH3ImageToVideo" if mode == "FL2VA" else "MiniMaxH3ReferenceToVideo")
    if not hasattr(comfy.sd.CLIPType, "MINIMAX"):
        raise RuntimeError("Update ComfyUI to a version with MiniMax H3 text encoder support.")

    encoder = resolve_weight("text_encoders", text_encoder, ENCODER)
    embeddings = folder_paths.get_folder_paths("embeddings")
    if plato_key not in (None, "none"):
        from .plato import load_plato_clip
        clip = load_plato_clip(encoder, folder_paths.get_full_path_or_raise("plato_keys", plato_key), embeddings)
    else:
        clip = comfy.sd.load_clip(ckpt_paths=[str(encoder)], embedding_directory=embeddings,
                                  clip_type=comfy.sd.CLIPType.MINIMAX)
    width, height, frames = geometry
    if mode == "FL2VA":
        vae = load_vae(video_vae, CONDITION_VIDEO_VAE, cache=vae_cache) if first is not None or last is not None else None
        conditions = conditioner.execute(clip, vae, prompt, width, height, frames, first, last).args[0]
        return conditions, clip

    sounds = audio_references or ((sound,) if sound is not None else ())
    if include_guide_audio is None:
        include_guide_audio = len(sounds) != 1
    videos, soundtracks = replay_guides((guide, *more_guides) if guide is not None else (),
                                        frames, video_megapixels, include_guide_audio)
    vae = load_vae(video_vae, CONDITION_VIDEO_VAE, cache=vae_cache) if pictures or videos else None
    reference_vae = load_vae(audio_vae, AUDIO_VAE, cache=vae_cache) if sounds or soundtracks else None
    conditions = conditioner.execute(
        clip, prompt, width, height, frames, vae=vae, audio_vae=reference_vae,
        ref_images={f"ref_image_{i}": img for i, img in enumerate(pictures)},
        ref_videos=videos or None, ref_video_audios=soundtracks or None,
        ref_audios={f"ref_audio_{i}": clip_audio for i, clip_audio in enumerate(sounds)} or None,
    ).args[0]
    return conditions, clip


def model_weight_inputs(*, show_model_types=False):
    vae_options = [SELECT_VAE, *folder_paths.get_filename_list("vae")]
    return [
        io.Combo.Input("checkpoint", options=checkpoint_names(),
                       display_name="Main Model (FL2VA / Ref2VA)" if show_model_types else "Model",
                       tooltip="Select a MiniMax H3 DiT from diffusion_models. Match the checkpoint type to the sampler: "
                               "FL2VA for text or first/last frames, Ref2VA for multimodal references."),
        io.Combo.Input("text_encoder", options=[SELECT_ENCODER, *folder_paths.get_filename_list("text_encoders")],
                       default=SELECT_ENCODER,
                       display_name="Text Encoder (Qwen3-VL)" if show_model_types else "Text Encoder",
                       tooltip="Select H3 Qwen3-VL 32B or, in V2, a smaller Qwen3-VL with a matching Plato Key."),
        io.Combo.Input("video_vae", options=vae_options, default=SELECT_VAE,
                       display_name="Video VAE (H3)" if show_model_types else "Video VAE",
                       tooltip="Select the MiniMax H3 video VAE from vae for visual reference encoding and frame decoding."),
        io.Combo.Input("audio_vae", options=vae_options, default=SELECT_VAE,
                       display_name="Audio VAE (H3)" if show_model_types else "Audio VAE",
                       tooltip="Select the MiniMax H3 audio VAE from vae for audio encoding and decoding."),
    ]


def additional_reference_audio_input(maximum=2):
    return io.Autogrow.Input(
        "additional_reference_audio", optional=True,
        template=io.Autogrow.TemplatePrefix(input=io.Audio.Input("reference_audio"), prefix="audio_", min=0, max=maximum),
        tooltip=f"Adds up to {maximum} independent reference clips on Tela v0.5.8 or newer.",
    )


def sampler_output_ports(*, include_images):
    outputs = [io.Latent.Output("video_latent"), io.Audio.Output("audio")]
    if include_images:
        outputs.append(io.Image.Output("images", tooltip="Decoded image frames at 24 fps. Audio is returned separately."))
        outputs.append(io.Latent.Output("av_latent", display_name="AV Latent",
                                        tooltip="Joint video and audio latent for refining the picture with fixed audio."))
    return outputs


def ref2va_frame_inputs(suffix=" (Ref2VA)"):
    """Optional frame locks for Ref2VA, kept with the reference pictures."""
    return [
        io.Image.Input("lock_first_frame", optional=True, display_name=f"First Frame{suffix}",
                       tooltip="Lock the first frame while keeping all ordinary reference pictures."),
        io.Image.Input("lock_last_frame", optional=True, display_name=f"Last Frame{suffix}",
                       tooltip="Lock the last frame while keeping the reference pictures."),
    ]


def persona_pack_input():
    return io.String.Input("persona_pack", display_name="Persona Pack", default="", optional=True, socketless=True,
                           advanced=True,
                           tooltip="Optionally add an existing Tela refmod by name or path when generating with frame locks.")


def add_frame_guides(conditions, geometry, first, last, *, video_vae, vae_cache=None):
    """Anchor the first and last frames on H3 conditioning, as MiniMaxH3AddGuide does."""
    MiniMaxH3AddGuide, _empty_av_latent = require_h3(
        "comfy_extras.nodes_minimax_h3", "MiniMaxH3AddGuide", "_empty_av_latent")

    width, height, frames = geometry
    latent = _empty_av_latent(width, height, frames)[0]
    vae = load_vae(video_vae, CONDITION_VIDEO_VAE, cache=vae_cache)
    for image, index in ((first, 0), (last, -1)):
        if image is not None:
            conditions = MiniMaxH3AddGuide.execute(conditions, latent, index, vae=vae, image=image).args[0]
    return conditions


def preview_frames_input(display_name, **kwargs):
    return io.Int.Input(
        "preview_frames", display_name=display_name, default=PREVIEW_DEFAULTS["frames"], min=1, max=128,
        tooltip="1 shows a still. Higher values request up to this many frames per video preview. "
                "The decoder may return fewer. More frames can slow sampling and increase data transfer.\n"
                "1 显示静帧。大于 1 时表示每次视频预览的最大帧数，实际帧数取决于解码器和当前采样窗口。"
                "帧数越多，传输量越大，采样可能变慢。",
        **kwargs,
    )


def sampler_schema(node_id, display_name, model_type=None):
    from comfy import samplers

    start = io.Combo.Input("start_from", options=["empty latent", "input latent"])
    prompt = io.String.Input("prompt", multiline=True)
    sampling = [
        io.Combo.Input("sampler", options=["euler", "lcm", "pika_6"] + (["piflow"] if model_type else [])),
        io.Int.Input("steps", default=6, min=1, max=100,
                     tooltip="Steps for the selected sampler and scheduler. The pika_6 preset uses six steps."),
        io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01),
        io.Int.Input("seed", default=66, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
        io.Combo.Input("vram_budget", options=BASE_VRAM_BUDGETS + (["24gb", "32gb"] if model_type else []),
                       default="auto", optional=model_type is not None),
    ]
    if model_type is None:
        model = io.Combo.Input("checkpoint", options=checkpoint_names(), display_name=None)
        controls = [start, io.Combo.Input("model_type", options=["Ref2VA", "FL2VA"]), model, prompt, *sampling]
    else:
        controls = [
            *model_weight_inputs(),
            start,
            *sampling,
            io.Float.Input("video_shift", default=12.0, min=1.0, max=24.0, step=0.1,
                           tooltip="Video flow shift."),
            prompt,
        ]

    if model_type == "FL2VA":
        media = [io.Image.Input("first_frame", optional=True, display_name="First Frame"),
                 io.Image.Input("last_frame", optional=True, display_name="Last Frame")]
    elif model_type == "Ref2VA":
        media = ref2va_inputs(accept_image_batches=True)
    else:
        media = [io.Image.Input("reference_image", optional=True, display_name="First Frame / Picture 1"),
                 io.Image.Input("last_frame", optional=True, display_name="Last Frame (FL2VA)"),
                 *ref2va_inputs()]

    inputs = [
        io.Latent.Input("samples", display_name="H3 Latent"),
        *controls,
        TelaLoRAStack.Input("lora_stack", optional=True, tooltip="Connect zero or more chained Tela Add LoRA nodes."),
        *media,
        io.Audio.Input("source_audio", optional=True, display_name="Keep Audio",
                       tooltip="Use this soundtrack with empty latent. Ignored with input latent."),
    ]
    if model_type is not None:
        inputs.append(io.Boolean.Input(
            "vae_tileshare", display_name="INT8 TileShare", default=False,
            optional=True, socketless=True, advanced=True,
            tooltip="Use Tela's INT8 TileShare video decoder in empty latent mode. Tile boundaries may be visible.",
        ))
        inputs.append(io.Boolean.Input(
            "force_single_pass", display_name="Force Single Pass", default=False,
            optional=True, socketless=True, advanced=True,
            tooltip="Sample the full clip as one window in empty latent mode. If VRAM is insufficient, raise the budget or use a shorter or smaller clip.",
        ))
        inputs.extend((
            io.Sigmas.Input("sigmas", display_name="Sigmas", optional=True,
                            tooltip="Connect a SIGMAS node to override the scheduler and step count."),
            io.Sampler.Input("sampler_override", display_name="Sampler Override", optional=True,
                             tooltip="Connect KSamplerSelect set to euler, lcm, or res_multistep. res_multistep requires Tela v0.5.8."),
            io.Combo.Input("attention_mode", options=list(ATTENTION_MODES), default="default",
                           display_name="Attention", optional=True, socketless=True, advanced=True,
                           tooltip="Use Tela's defaults, force dense attention, or enable Spark-H3 where supported."),
            io.Combo.Input("scheduler", options=["default", *samplers.SCHEDULER_NAMES], default="default",
                           display_name="Scheduler", optional=True, socketless=True, advanced=True,
                           tooltip="Use the sampler's default schedule or a ComfyUI scheduler. A connected SIGMAS input takes precedence."),
            io.Float.Input("audio_shift", display_name="Audio Shift", default=AUDIO_SHIFT, min=0.1, max=24.0,
                           step=0.1, optional=True, socketless=True, advanced=True, tooltip="Audio flow shift."),
            io.String.Input("custom_vram_budget", display_name="Custom VRAM Budget", default="",
                            optional=True, socketless=True, advanced=True,
                            tooltip="Optional Tela budget such as 7230mb or 24gb. Overrides the VRAM Budget menu."),
            io.Boolean.Input("live_preview", display_name="Live Preview", default=False,
                             optional=True, socketless=True, advanced=True,
                             tooltip="Show sampling previews when starting from an empty latent on Tela ABI 4 or 5."),
        ))
        if model_type == "Ref2VA":
            inputs.append(additional_reference_audio_input())
        preview_widget = dict(optional=True, socketless=True, advanced=True)
        inputs.extend((
            io.Float.Input("preview_interval", display_name="Preview Refresh Interval (s)",
                           default=PREVIEW_DEFAULTS["interval"], min=0.25, max=10.0, step=0.25, **preview_widget),
            io.Int.Input("preview_size", display_name="Preview Long Edge",
                         default=PREVIEW_DEFAULTS["size"], min=64, max=1024, step=8, **preview_widget),
            preview_frames_input("Preview Frames", **preview_widget),
            io.Int.Input("preview_fps", display_name="Preview Playback FPS",
                         default=PREVIEW_DEFAULTS["fps"], min=1, max=30, **preview_widget),
            io.Combo.Input("preview_decoder", display_name="Preview Decoder",
                           options=PREVIEW_DECODERS, default=PREVIEW_DEFAULTS["decoder"], tooltip=PREVIEW_TOOLTIP,
                           **preview_widget),
        ))
        if model_type == "Ref2VA":
            # Appended last so widget values saved by earlier workflows keep their positions.
            inputs.extend((*ref2va_frame_inputs(), persona_pack_input()))
        inputs.append(residency_input())

    return io.Schema(
        node_id=node_id,
        display_name=display_name,
        category="Mie/Tela",
        is_deprecated=model_type is None,
        description="Use an empty H3 latent to generate or a populated H3 latent to refine. Connect an optional stack of independently weighted Tela LoRAs.",
        inputs=inputs,
        outputs=sampler_output_ports(include_images=model_type is not None),
    )


def residency_input():
    return io.Combo.Input("residency_policy", display_name="Model Residency", options=POLICIES, default=AUTOMATIC,
                          optional=True, socketless=True, advanced=True,
                          tooltip="Automatic keeps the Tela model loaded while VRAM permits. Release After Run frees it after sampling.")


class ResidencyPolicyInput:
    @classmethod
    def validate_inputs(cls, residency_policy=AUTOMATIC):
        # Validate only this combo so ComfyUI still checks every other input.
        try:
            normalize_residency(residency_policy)
        except ValueError as exc:
            return str(exc)
        return True


class TelaFL2VASampler(ResidencyPolicyInput, TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        return sampler_schema("MieTelaFL2VASampler", "Tela FL2VA Sampler 🐑", "FL2VA")

    @classmethod
    def execute(cls, first_frame=None, **inputs):
        return sample_h3(model_type="FL2VA", reference_image=first_frame, **inputs)


class TelaRef2VASampler(ResidencyPolicyInput, TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        return sampler_schema("MieTelaRef2VASampler", "Tela Ref2VA Sampler 🐑", "Ref2VA")

    @classmethod
    def execute(cls, lock_first_frame=None, lock_last_frame=None, **inputs):
        inputs.pop("reference_video_fps", None)  # Ignore values sent by earlier API workflows.
        return sample_h3(model_type="Ref2VA", frame_locks=(lock_first_frame, lock_last_frame), **inputs)


class TelaH3Sampler(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        return sampler_schema("MieTelaH3Sampler", "Tela H3 Sampler 🐑")

    @classmethod
    def execute(cls, **inputs):
        return sample_h3(**inputs, allow_auto_vae=True)


def tela_sampler_name(comfy_sampler):
    from comfy import samplers

    function = getattr(comfy_sampler, "sampler_function", None)
    has_options = getattr(comfy_sampler, "extra_options", None) or getattr(comfy_sampler, "inpaint_options", None)
    if function is not None and not has_options:
        for name in SAMPLER_OVERRIDES:
            if function is samplers.sampler_object(name).sampler_function:
                return name
    raise ValueError("Tela Sampler Override supports KSamplerSelect set to euler, lcm, or res_multistep without extra options.")


def validate_frame_pins(frame_pins, frames, frame_locks):
    first, last = frame_locks or (None, None)
    occupied = {}
    if first is not None:
        occupied[0] = "First Frame"
    if last is not None:
        occupied[frames - 1] = "Last Frame"
    for number, (index, image) in enumerate(frame_pins, 1):
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise ValueError(f"Frame pin {number} needs an integer frame index.")
        if not 0 <= index < frames:
            raise ValueError(f"Frame {index} is out of range for this {frames}-frame video (0 to {frames - 1}).")
        if index in occupied:
            raise ValueError(f"Frame {index} is assigned by both {occupied[index]} and frame pin {number}.")
        if (not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[0] != 1
                or min(image.shape[1:3]) < 1 or image.shape[3] not in (1, 3, 4)):
            raise ValueError(f"Frame pin {number} for frame {index} needs one IMAGE.")
        occupied[index] = f"frame pin {number}"


def validate_extend(anchors, *, start_from):
    """Check what the plugin needs for the anchors; Tela reports lengths, positions and settings they cannot take."""
    if start_from != "empty latent":
        raise ValueError("Tela Extend Settings needs Start From set to empty latent. Connect it to the first-pass sampler only; "
                         "refinement passes replay the latent and cannot take an anchor.")
    if not all(Path(spec["clip"]).is_file() for spec in anchors):
        raise ValueError("The extend anchor clip is missing, probably because ComfyUI's temp folder was cleared. "
                         "Change a value on Tela Extend Settings so it runs again.")


PICTURE_SIZE_MODES = ("auto", "max", "custom")
MAX_REFERENCE_SHORT_EDGE = 2048
_PICTURE_SLOT = re.compile(r"^(size_mode|megapixels|prompt_only)_(\d+)$")
_VIDEO_SLOT = re.compile(r"^video_(megapixels|prompt_only)_(\d+)$")


def ref_short_edge_megapixels(width, height):
    """Megapixels of a picture sent with Size max: at most 2048 px on the short edge, as with --ref :max."""
    scale = min(1.0, MAX_REFERENCE_SHORT_EDGE / min(width, height))
    return width * scale * height * scale / (1024 * 1024)


def picture_settings(inputs):
    """Take the per-picture controls out of a References node's inputs and keep the pictures that change a default."""
    slots = {}
    for key in [key for key in inputs if _PICTURE_SLOT.match(key)]:
        field, number = _PICTURE_SLOT.match(key).groups()
        slots.setdefault(int(number), {})[field] = inputs.pop(key)
    settings = {}
    for number, slot in slots.items():
        mode, megapixels = slot.get("size_mode", "auto"), slot.get("megapixels", 1.0)
        prompt_only = slot.get("prompt_only", False)
        if mode not in PICTURE_SIZE_MODES:
            raise ValueError(f"Picture {number + 1} Size must be auto, max or custom, got {mode!r}.")
        if mode == "custom" and not (type(megapixels) in (int, float) and 0.01 <= megapixels <= 16):
            raise ValueError(f"Picture {number + 1} Megapixels must be between 0.01 and 16, got {megapixels!r}.")
        if prompt_only not in (True, False):
            raise ValueError(f"Picture {number + 1} Prompt Only must be true or false, got {prompt_only!r}.")
        if mode != "auto" or prompt_only:
            settings[number] = {"size_mode": mode, "megapixels": megapixels if mode == "custom" else None,
                                "prompt_only": prompt_only}
    return settings


def reference_picture_options(settings, reference_images, pictures, offset=0):
    """Megapixels per picture in Tela's order, 0 for Tela's own size, and the 0-based indices of prompt-only pictures.

    offset counts the pictures in front of Reference Pictures.
    """
    megapixels = [0.0] * offset
    prompt_refs = []
    for number, image in zip(ordered_reference_numbers(reference_images), pictures):
        slot = settings.get(number, {})
        if slot.get("size_mode") == "max":
            megapixels.append(ref_short_edge_megapixels(image.shape[-2], image.shape[-3]))
        else:
            megapixels.append(slot.get("megapixels") or 0.0)
        if slot.get("prompt_only"):
            prompt_refs.append(len(megapixels) - 1)
    return megapixels, prompt_refs


def video_settings(inputs):
    """Take the per-video controls out of a References node's inputs and keep those that are set."""
    settings = {}
    for key in [key for key in inputs if _VIDEO_SLOT.match(key)]:
        field, number = _VIDEO_SLOT.match(key).groups()
        value = inputs.pop(key)
        if value:
            settings.setdefault(int(number), {})[field] = value
    return settings


def reference_video_options(settings, reference_video, more_videos, megapixels):
    """The area of the guides and the 0-based indices of prompt-only guides.

    The shared area stays one value, or becomes a list with one per guide when a guide has its own.
    """
    numbers = [0] if reference_video is not None else []
    numbers.extend(number + 1 for number in ordered_reference_numbers(more_videos))
    slots = [settings.get(number, {}) for number in numbers]
    if any("megapixels" in slot for slot in slots):
        megapixels = [slot.get("megapixels", megapixels) for slot in slots]
    return megapixels, [index for index, slot in enumerate(slots) if slot.get("prompt_only")]


def validate_controlnet(spec, *, start_from):
    """Check what the plugin needs for a ControlNet render; Tela reports the settings it cannot combine with one."""
    if start_from != "empty latent":
        raise ValueError("Tela ControlNet Settings needs Start From set to empty latent. Connect it to the first-pass "
                         "sampler only; refinement passes replay the latent without control.")
    if not Path(spec["control"]).is_file():
        raise ValueError("The control clip is missing, probably because ComfyUI's temp folder was cleared. "
                         "Change a value on Tela ControlNet Settings so it runs again.")


def sample_h3(samples, start_from, model_type, checkpoint, prompt, sampler, steps, denoise, seed,
              vram_budget="auto", lora_stack=None, reference_image=None, last_frame=None, reference_images=None,
              reference_video=None, reference_audio=None, source_audio=None, video_shift=12.0,
              text_encoder=None, video_vae=None, audio_vae=None, *, allow_auto_vae=False, vae_tileshare=False,
              force_single_pass=False, sigmas=None, sampler_override=None, attention_mode="default", scheduler="default",
              audio_shift=AUDIO_SHIFT, custom_vram_budget="", live_preview=False, additional_reference_audio=None,
              additional_reference_videos=None, video_megapixels=0.0, video_settings=None,
              preview_interval=PREVIEW_DEFAULTS["interval"], preview_size=PREVIEW_DEFAULTS["size"],
              preview_frames=PREVIEW_DEFAULTS["frames"], preview_fps=PREVIEW_DEFAULTS["fps"],
              preview_decoder=PREVIEW_DEFAULTS["decoder"], window_settings=None, strict_runtime_options=False,
              frame_locks=None, persona_pack="", residency_policy=AUTOMATIC, frame_pins=(), decode_images=True,
              preserved_audio=None, audio_history_steps=0, audio_prefix=None, drift_steps=0, native_upscale=None,
              vae_cache=None, preload_codecs="default", ram_budget="auto", gpu_limit="", refiner_residency="auto",
              cfg=1.0, negative_prompt="", guidance="linear", slg="off", spectral=None, refmod_entries=(),
              step_cache=None, video_codec=None, video_preset=None, strict_fastpath="default",
              include_guide_audio=None, plato_key=None, keep_comfy_models=False, canvas=None, audio_mode="auto",
              lock_start_s=0.0, lock_end_s=0.0, extend=None, picture_settings=None, cuda_graph="default",
              qkv_chunk="default", spark_tuning=None, reuse=None, attention_precision="default",
              decoder_precision="default", text_quant="default", ref_tokens=None, ref_cache="default",
              controlnet=None, one_shot="default", prefix_noise_aug=0., gpu_device=None):
    if video_codec is not None or video_preset is not None:
        raise ValueError("Tela Video Encoding Options needs a video file renderer. H3 samplers return frames. "
                         "Choose the encoder on your Save Video node.")
    if refmod_entries and model_type != "Ref2VA":
        raise ValueError("Connect Tela RefMod Options to Ref2VA. FL2VA does not support RefMods.")
    split_steps = None
    if native_upscale:
        if start_from != "empty latent" or denoise != 1.:
            raise ValueError("Native upscale requires empty latent and denoise 1. Set refinement on Native Upscale Settings.")
        if "+" in native_upscale["mode"]:
            split_steps = tuple(map(int, native_upscale["mode"].split("+")))
            steps = sum(split_steps)
    if not allow_auto_vae:
        for label, selection, directory, placeholder in (
            ("Text Encoder", text_encoder, "text_encoders", SELECT_ENCODER),
            ("Video VAE", video_vae, "vae", SELECT_VAE),
            ("Audio VAE", audio_vae, "vae", SELECT_VAE),
        ):
            if selection in (None, "", "auto", placeholder):
                raise ValueError(f"Select a {label} file from ComfyUI's {directory} model paths.")

    video, audio_latent = split_latents(samples)
    video_mask = temporal_noise_mask(samples, video)
    if video_mask is not None and start_from != "input latent":
        raise ValueError("Connect the masked latent to a sampler with Start From set to input latent.")
    geometry = video_geometry(video)
    frames = geometry[2]
    if extend:
        validate_extend(extend, start_from=start_from)
    if start_from == "input latent":
        if audio_mode != "auto":
            raise ValueError("Audio Mode applies to empty latent generation. Set Audio Mode to auto for input latent.")
        # Both stages of a two-stage graph can share one References node.
        if lock_start_s or lock_end_s:
            logger.info("[Mie-Tela] Lock Start and Lock End apply to generation; the input latent pass ignores them.")
    frame_pins = tuple(frame_pins or ())
    if controlnet:
        validate_controlnet(controlnet, start_from=start_from)
    if frame_pins:
        if model_type != "Ref2VA" or start_from != "empty latent":
            raise ValueError("Frame Pins require Ref2VA with Start From set to empty latent.")
        validate_frame_pins(frame_pins, frames, frame_locks)
    return_images = not allow_auto_vae
    if vae_cache is None:
        vae_cache = {}
    if denoise == 0 and sigmas is None:
        if preserved_audio is not None:
            out_audio = preserved_audio
        elif start_from == "empty latent" and source_audio is not None:
            out_audio = fit_audio_to_frames(source_audio, frames)
            audio_latent = None
        elif audio_latent is not None and audio_latent.shape[-1] and torch.count_nonzero(audio_latent):
            from comfy_extras.nodes_audio import vae_decode_audio

            out_audio = vae_decode_audio(load_vae(audio_vae, AUDIO_VAE, cache=vae_cache), {"samples": audio_latent})
        else:
            out_audio = silent_audio(frames)
        if preserved_audio is None:
            out_audio = trim_decoded_audio(out_audio, frames)
        return sampler_outputs({"samples": video}, out_audio, video_vae, return_images=return_images,
                               vae_cache=vae_cache, audio_vae=audio_vae, audio_latent=audio_latent,
                               decode_images=decode_images)

    if checkpoint == MISSING_CHECKPOINT:
        raise ValueError("Select a checkpoint for the Tela H3 sampler.")
    if not prompt.strip():
        raise ValueError("Enter a prompt for the Tela H3 sampler.")
    vram_budget = effective_vram_budget(vram_budget, custom_vram_budget)
    host_options = host_memory_options(preload_codecs, ram_budget, strict_fastpath, one_shot)
    if prefix_noise_aug:
        require_prefix_noise(find_executable())
        if start_from == "empty latent":
            host_options["prefix-noise-aug"] = f"{prefix_noise_aug:.9g}"
    if start_from == "empty latent" and plato_key not in (None, "none"):
        host_options["plato-key"] = folder_paths.get_full_path_or_raise("plato_keys", plato_key)
    if step_cache is not None:
        host_options["step-cache"] = step_cache
    if spectral is not None:
        # Use the same Tela option on native generation, replay and the CLI fallback.
        host_options["spectral"] = spectral
    limit = parse_gpu_limit(gpu_limit)
    if limit is not None:
        host_options["gpu-limit"] = str(limit)
    if start_from == "empty latent" and refiner_residency != "auto":
        host_options["refiner-residency"] = refiner_residency
    if start_from == "input latent" and (cfg != 1.0 or negative_prompt or
                                         guidance not in ("", "off", "linear") or slg not in ("", "off")):
        raise ValueError("Tela Guidance Settings cannot be encoded in Mie-Tela's input latent replay request.")
    if start_from == "empty latent":
        if guidance and guidance != "linear":
            host_options["guidance"] = guidance
        if slg and slg != "off":
            host_options["slg"] = slg
    # The plan and precision options apply to generation, replay and the CLI fallback alike.
    host_options.update(tuning_options(
        cuda_graph=cuda_graph, qkv_chunk=qkv_chunk, spark_tuning=spark_tuning, reuse=reuse,
        attention_precision=attention_precision, decoder_precision=decoder_precision, text_quant=text_quant))
    # Tela prunes reference tokens while it packs a request. A replayed request is packed already, but can be cached.
    host_options.update(reference_token_options(ref_tokens if start_from == "empty latent" else None, ref_cache))
    if ref_tokens and start_from != "empty latent":
        logger.info("[Mie-Tela] Reference Tokens apply to first-pass generation; latent replay keeps its packed references.")
    if start_from == "input latent":
        logger.info("[Mie-Tela] Latent replay: preload-codecs=off (requested %s), ram-budget=%s",
                    preload_codecs, host_options.get("ram-budget", "auto"))
    elif host_options:
        logger.info("[Mie-Tela] Runtime options: %s", " ".join(f"{k}={v}" for k, v in option_items(host_options)))
    audio_references = ordered_reference_audio(reference_audio, additional_reference_audio)
    if len(audio_references) > 1 and source_audio is not None and start_from == "empty latent":
        raise ValueError("Keep Audio uses one fixed soundtrack. Disconnect it to generate audio from multiple reference clips.")
    reference_audio = audio_references[0] if len(audio_references) == 1 else None
    extra = ordered_reference_pictures(reference_images)
    guides = [clip for clip in (reference_video, *ordered_reference_pictures(additional_reference_videos))
              if clip is not None]
    video_megapixels, prompt_guides = reference_video_options(video_settings or {}, reference_video,
                                                              additional_reference_videos, video_megapixels)
    lock_first, lock_last = frame_locks or (None, None)
    locked = model_type == "Ref2VA" and (lock_first is not None or lock_last is not None)
    validate_reference_inputs(model_type, primary_picture=reference_image is not None,
                              extra_picture_count=len(extra), guide=bool(guides),
                              audio=bool(audio_references), has_frame_lock=locked or bool(frame_pins),
                              has_refmod=bool(refmod_entries), has_canvas=canvas is not None)
    if last_frame is not None and model_type != "FL2VA":
        raise ValueError("The last frame socket is for FL2VA. Use Reference Pictures in Ref2VA.")
    if guides and all(isinstance(clip, torch.Tensor) for clip in guides):
        # IMAGE batches never have a soundtrack, even with Include selected.
        include_guide_audio = False
    reference_video, *more_guides = [InputImpl.VideoFromComponents(Types.VideoComponents(
        images=clip, frame_rate=Fraction(H3_FPS),
    )) if isinstance(clip, torch.Tensor) else clip for clip in guides] or [None]

    first = reference_image if model_type == "FL2VA" else None
    pictures = [image for image in (reference_image, *extra) if image is not None] if model_type == "Ref2VA" else []
    picture_megapixels, prompt_refs = reference_picture_options(picture_settings or {}, reference_images, extra,
                                                                offset=int(reference_image is not None))
    if any(picture_megapixels) and start_from != "empty latent":
        logger.info("[Mie-Tela] Picture Size applies to generation; the input latent pass ignores it.")
    if sampler_override is not None:
        sampler = tela_sampler_name(sampler_override)
    split_pika = split_steps is not None and sampler == "pika_6"
    if split_pika and steps != 6:
        raise ValueError("Pika 6 requires M+N = 6. Try 4+2 or 5+1 in Native Upscale Settings.")
    sampler, schedule = sampling_profile(sampler, steps, denoise, video_shift, custom_sigmas=sigmas, scheduler=scheduler)
    if split_steps and len(schedule) != steps + 1:
        raise ValueError(f"Native upscale {native_upscale['mode']} needs {steps + 1} SIGMAS values "
                         f"({steps} steps including the final transition to zero), got {len(schedule)}.")
    spark = ATTENTION_MODES[attention_mode]
    loras = lora_stack or ()
    if start_from == "empty latent":
        if torch.count_nonzero(video) or (audio_latent is not None and torch.count_nonzero(audio_latent)):
            raise ValueError("This H3 latent contains samples. Set start_from to input latent.")
        explicit_schedule = (split_pika or sigmas is not None or sampler_override is not None
                             or scheduler != "default" or sampler == "piflow")
        # Default M+N uses Tela's own schedule and split validation, which can differ from local sigmas.
        if split_steps and explicit_schedule and native_upscale.get("split_sigma", 0) >= float(schedule[split_steps[0] - 1]):
            raise ValueError("split_sigma must be below the previous sigma. Use 0 for automatic.")
        precision = ".9g" if explicit_schedule else ".8g"
        knots = ",".join(format(sigma, precision) for sigma in schedule.tolist())
        audio_mode, audio_input = sampler_generation_audio(source_audio, reference_audio, audio_mode)
        if canvas is not None and canvas.valid != frames and audio_mode == "forced" and audio_input is not None:
            audio_input = fit_audio_to_frames(audio_input, frames)
        if canvas is not None and canvas.valid != frames and extend:
            # Tela counts a negative at from the end of the padded clip, which is cut off again.
            extend = [{**spec, "at": spec["at"] - (frames - canvas.valid)} if spec["at"] < 0 else spec for spec in extend]
        audio_mode = lock_audio(audio_mode, lock_start_s, lock_end_s, frames)
        if audio_mode.startswith("forced:") and "audio_lock" not in executable_features(find_executable()):
            raise ValueError(f"Lock Start and Lock End require Tela v0.5.19 or newer. {UPGRADE_TELA_HINT}")
        # The single sound slot replaces guide audio. Use the ABI 5 reference array
        # even for one voice when the user explicitly wants both tracks.
        separate_clips = len(audio_references) > 1 or (
            include_guide_audio and reference_video is not None and reference_audio is not None
            and audio_mode == "generate")
        if separate_clips:
            audio_input = None
        if audio_prefix is not None:
            if source_audio is not None or audio_references or lock_start_s or lock_end_s:
                raise ValueError("Windowed audio history needs its single forced audio track for the previous segment. "
                                 "Disconnect Keep Audio and separate voice clips, set Lock Start and Lock End to 0, "
                                 "or select video_only.")
            # Round the end up. Tela copies at most the supplied PCM sample count.
            rate = audio_prefix["sample_rate"]
            end_ms = (audio_prefix["waveform"].shape[-1] * 1000 + rate - 1) // rate
            audio_mode, audio_input = f"forced:0ms-{end_ms}ms", audio_prefix
        pins, refmods = (), ()
        if locked or frame_pins:
            locks = [(image, index) for image, index in ((lock_first, 0), (lock_last, frames - 1)) if image is not None]
            locks.extend((image, int(index)) for index, image in frame_pins)
            # Append the anchors after ordinary pictures to preserve their prompt numbering.
            pins = [None] * len(pictures) + [index for _, index in locks]
            pictures.extend(image for image, _ in locks)
            # The anchors keep Tela's own size.
            picture_megapixels.extend(0.0 for _ in locks)
            if persona_pack and persona_pack.strip():
                refmods = (named_pack(persona_pack.strip()),)
        refmods = (*refmods, *refmod_entries)
        latent, audio, images = generate_latent(
            checkpoint, prompt, geometry, seed, vram_budget, sampler, knots, loras,
            pictures, reference_video, audio_input, first, last_frame, video_shift=video_shift, audio_mode=audio_mode,
            picture_megapixels=picture_megapixels, prompt_refs=prompt_refs, prompt_guides=prompt_guides,
            text_encoder=text_encoder, video_vae=video_vae, audio_vae=audio_vae, preview=return_images and decode_images,
            vae_tileshare=vae_tileshare, force_single_pass=force_single_pass, spark=spark,
            explicit_schedule=explicit_schedule, audio_shift=audio_shift, live_preview=live_preview,
            preview_settings={"interval": preview_interval, "size": preview_size, "frames": preview_frames,
                              "fps": preview_fps, "decoder": preview_decoder} if live_preview else None,
            more_guides=more_guides, video_megapixels=video_megapixels,
            audio_refs=audio_references if separate_clips else (),
            # Legacy graphs leave soundtrack selection to the original ABI-specific worker.
            include_guide_audio=include_guide_audio is None or (include_guide_audio and audio_input is None),
            window_settings=window_settings, strict_runtime_options=strict_runtime_options,
            host_options=host_options, cfg=cfg, negative_prompt=negative_prompt,
            pins=pins, refmods=refmods, residency_policy=residency_policy, native_upscale=native_upscale,
            return_audio_latent=return_images and canvas is None, keep_comfy_models=bool(keep_comfy_models), extend=extend,
            gpu_device=gpu_device,
            controlnet=controlnet, **({"canvas": canvas} if canvas is not None else {}),
        )
        if canvas is not None:
            msg = "H3 Canvas composites pixels after decoding. Use images for the complete result."
            return io.NodeOutput(ExecutionBlocker(msg), trim_decoded_audio(audio, canvas.valid),
                                 images, ExecutionBlocker(msg))
        generated_audio = latent.pop("generated_audio", None)
        return sampler_outputs(latent, audio, video_vae, return_images=return_images, images=images,
                               audio_vae=audio_vae, audio_latent=generated_audio,
                               vae_cache=vae_cache, decode_images=decode_images)

    # Replay bypasses Tela's reference encoder. Validate files before loading CLIP.
    if refmod_entries:
        from .refmod_replay import replay_blocks
        blocks = replay_blocks(refmod_entries)
        logger.info("Tela Ref2VA replay: %d RefMod entries, %d reference blocks.", len(refmod_entries), len(blocks))
    else:
        blocks = []
    positive, clip = encode_conditions(model_type, geometry, prompt, first, last_frame, pictures,
                                       reference_video, reference_audio,
                                       text_encoder=text_encoder, video_vae=video_vae, audio_vae=audio_vae,
                                       vae_cache=vae_cache, audio_references=audio_references, more_guides=more_guides,
                                       video_megapixels=video_megapixels,
                                       include_guide_audio=include_guide_audio, plato_key=plato_key)
    # As in Tela, only the text encoder sees these references. ComfyUI writes one block per picture, then one per video.
    prompt_blocks = {*prompt_refs, *(len(pictures) + index for index in prompt_guides)}
    if prompt_blocks:
        positive = [[text, {**meta, "minimax_refs": [block for index, block in enumerate(meta.get("minimax_refs") or ())
                                                     if index not in prompt_blocks]}] for text, meta in positive]
    if persona_pack and persona_pack.strip():
        logger.info("Persona Pack applies to empty latent generation with locked frames. Input latent refinement ignores it.")
    if locked:
        positive = add_frame_guides(positive, geometry, lock_first, lock_last, video_vae=video_vae, vae_cache=vae_cache)
    if blocks:
        positive = [[text, {**meta, "minimax_refs": [*(meta.get("minimax_refs") or ()), *blocks]}]
                    for text, meta in positive]
    if audio_history_steps:
        # The input contains just the audio prefix. Decode after the joint replay.
        out_audio = None
    elif preserved_audio is not None:
        # The segment API carries the original PCM alongside the AV conditioning.
        out_audio = preserved_audio
    elif audio_latent is not None and audio_latent.shape[-1]:
        from comfy_extras.nodes_audio import vae_decode_audio

        if not matches_audio_grid(audio_latent, frames):
            audio_latent = align_audio_latent(audio_latent, frames)
        out_audio = vae_decode_audio(load_vae(audio_vae, AUDIO_VAE, cache=vae_cache), {"samples": audio_latent})
    else:
        out_audio = silent_audio(frames)
    # ComfyUI tracks patchers by weak reference. Keep them alive through the VRAM handoff.
    refined = refine_latent(video, audio_latent, positive, checkpoint, loras, sampler, schedule, seed, vram_budget,
                            video_shift, spark=spark, audio_shift=audio_shift, residency_policy=residency_policy,
                            host_options=host_options, keep_comfy_models=bool(keep_comfy_models),
                            gpu_device=gpu_device,
                            video_mask=video_mask, audio_history_steps=audio_history_steps, drift_steps=drift_steps,
                            prefix_noise_aug=prefix_noise_aug)
    del clip
    if audio_history_steps:
        audio_latent = refined.pop("generated_audio")
        # ComfyUI's generic audio helper normalizes each clip independently.
        # Keep the H3 decoder's gain so the next segment matches Tela's PCM.
        decoder = load_vae(audio_vae, AUDIO_VAE, cache=vae_cache)
        wave = decoder.decode(audio_latent).movedim(-1, 1)
        rate = getattr(decoder, "audio_sample_rate_output", getattr(decoder, "audio_sample_rate", 32000))
        out_audio = {"waveform": wave.contiguous(), "sample_rate": rate}
    if preserved_audio is None:
        out_audio = trim_decoded_audio(out_audio, frames)
    return sampler_outputs(refined, out_audio, video_vae, return_images=return_images, vae_cache=vae_cache,
                           audio_vae=audio_vae, audio_latent=audio_latent, decode_images=decode_images)
