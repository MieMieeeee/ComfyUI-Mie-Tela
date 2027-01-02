"""Local CLI media transport for non-latent nodes."""

from fractions import Fraction
from io import BytesIO
import logging
from pathlib import Path
import shutil
import struct

import folder_paths
from comfy import model_management
from comfy_api.latest import io

from .gpu_device import cli_device, device_handoff
from .backend import (find_executable, metadata_arguments, prepare_vram_for_subprocess, require_prefix_noise,
                      run_output_process, spectral_wire_options, tela_subprocess_env)
from .latent_node import gate_reblock_reuse
from .latent_worker import option_items
from .nodes import ordered_reference_pictures, save_reference
from .runtime_tuning import REFERENCE_KEYS, TUNING_KEYS, reference_token_options, tuning_options
from .sampler_node import ATTENTION_MODES, host_memory_options, parse_gpu_limit

logger = logging.getLogger(__name__)

SELECT = "Choose a model"


def runtime_args(settings, *, h3=False, work=None, frames=None, magi2=False):
    """Translate the connected settings into CLI arguments. VRAM is resolved by the caller."""
    opts = runtime_values(settings, h3=h3, frames=frames, magi2=magi2)
    if "prompt-neg" in opts:
        path = work / "negative.txt"
        path.write_text(opts["prompt-neg"], encoding="utf-8")
        opts["prompt-neg"] = "@" + str(path.relative_to(work.parent))
    return [value for key, val in option_items(opts) for value in ("--" + key, str(val))]


def runtime_values(settings, *, h3=False, frames=None, magi2=False):
    if not settings:
        return {}
    if settings.get("native_upscale"):
        raise ValueError("Native latent upscale needs an H3 video sampler.")
    if settings.get("live_preview"):
        raise ValueError("Live previews require H3 Image V2 or an H3 video sampler.")
    if settings.get("extend"):
        raise ValueError("Tela Extend Settings needs Tela FL2VA Sampler V2 or Tela Ref2VA Sampler V2 "
                         "(video generation from empty latent).")
    if settings.get("controlnet"):
        raise ValueError("Tela ControlNet Settings needs Tela FL2VA Sampler V2 or Tela Ref2VA Sampler V2 "
                         "(video generation from empty latent).")
    opts = host_memory_options(settings.get("preload_codecs", "default"), settings.get("ram_budget", "auto"),
                               settings.get("strict_fastpath", "default"), settings.get("one_shot", "default"))
    if "spectral" in settings:
        opts["spectral"] = settings["spectral"]
    if "step_cache" in settings:
        opts["step-cache"] = settings["step_cache"]
    if settings.get("video_codec"):
        opts["video-codec"] = settings["video_codec"]
        if settings.get("video_preset"):
            opts["video-preset"] = settings["video_preset"]
    limit = parse_gpu_limit(settings.get("gpu_limit", ""))
    if limit is not None:
        opts["gpu-limit"] = str(limit)
    if settings.get("prefix_noise_aug"):
        if not (h3 or magi2):
            raise ValueError("Tela Prefix Noise Options requires an H3 render.")
        require_prefix_noise(find_executable())
        opts["prefix-noise-aug"] = f"{settings['prefix_noise_aug']:.9g}"
    if "cfg" in settings:
        if not (h3 or magi2):
            raise ValueError("Tela Guidance Settings requires an H3 render.")
        opts["cfg"] = str(settings["cfg"])
        if settings.get("negative_prompt"):
            opts["prompt-neg"] = settings["negative_prompt"]
        for key, default in (("guidance", "linear"), ("slg", "off")):
            if settings.get(key) and settings[key] != default:
                opts[key] = settings[key]
    if h3 or magi2:
        spark = ATTENTION_MODES[settings.get("attention_mode", "default")]
        if spark is not None:
            opts["spark"] = spark
        if h3 and settings.get("refiner_residency", "auto") != "auto":
            opts["refiner-residency"] = settings["refiner_residency"]
    # Tela Tuning Settings. Which model takes which option is up to Tela.
    opts.update(tuning_options(**{key: settings[key] for key in TUNING_KEYS if key in settings}))
    opts.update(reference_token_options(**{key: settings[key] for key in REFERENCE_KEYS if key in settings}))
    if settings.get("force_single_pass") or settings.get("window_settings"):
        if frames is None:
            raise ValueError("Window Settings needs a video generation node.")
        if settings.get("force_single_pass"):
            if not frames:
                raise ValueError("Set Frames to use Force Single Pass.")
            opts["window-frames"] = frames
        else:
            windows = settings["window_settings"]
            for key in ("window_frames", "window_overlap", "window_blend", "window_rope"):
                if key in windows:
                    opts[key.replace("_", "-")] = windows[key]
        reblock_reuse = (settings.get("window_settings") or {}).get("reblock_reuse")
        if reblock_reuse:
            gate_reblock_reuse(find_executable(), settings["window_settings"])
            opts["spark-reblock-reuse"] = reblock_reuse
    return opts


def weight_input(name, category, label):
    return io.Combo.Input(name, options=[SELECT, *folder_paths.get_filename_list(category)],
                          default=SELECT, display_name=label)


def weight_path(category, selection):
    if not selection or selection == SELECT:
        raise ValueError(f"Choose a file from {category}.")
    return Path(folder_paths.get_full_path_or_raise(category, selection)).resolve()


def pictures_input():
    return io.Autogrow.Input(
        "reference_images", optional=True, display_name="Reference Pictures",
        template=io.Autogrow.TemplatePrefix(input=io.Image.Input("picture"),
                                           prefix="ref_image_", min=0, max=100),
        tooltip="Each connected slot adds all images in its batch, in order. 每个接口按批次顺序传入全部图片。",
    )


def write_pictures(references, work):
    paths = []
    for batch in ordered_reference_pictures(references):
        if not len(batch):
            raise ValueError("A reference IMAGE batch is empty.")
        for frame in batch:
            model_management.throw_exception_if_processing_interrupted()
            paths.append(save_reference(frame.unsqueeze(0), work / f"ref-{len(paths)}.png"))
    return paths


def write_prompt(work, prompt):
    path = work / "prompt.txt"
    path.write_text(prompt, encoding="utf-8")
    return "@" + str(path.relative_to(work.parent))


def keep_comfy_models(settings):
    """The Runtime Settings switch, False for old chains and disconnected options."""
    return bool(settings) and settings.get("keep_comfy_models") is True


def cli_handoff(settings, budget):
    return dict(vram_budget=budget, keep_comfy_models=keep_comfy_models(settings),
                **device_handoff((settings or {}).get("gpu_device")))


def run_cli(task, build, name, *, vram_budget=None, keep_comfy_models=False, device=None, poll_preview=None):
    """Keep the diagnostic log. Only successful video outputs outlive their caller.

    vram_budget is the job's own --vram-budget text; with keep_comfy_models it bounds how much
    VRAM ComfyUI has to free. Callers without a budget keep the full unload.
    """
    executable = find_executable()
    output = task / name
    target = {"device": device} if device is not None else {}
    command = [str(executable), "render", *cli_device(target), *metadata_arguments(executable), *build, "-o", name]
    if "--spectral" in build:
        i = command.index("--spectral") + 1
        command[i] = spectral_wire_options({"spectral": command[i]}, executable)["spectral"]
    prepare_vram_for_subprocess(model_management, vram_budget=vram_budget, keep_comfy_models=keep_comfy_models, **target)
    try:
        def check():
            model_management.throw_exception_if_processing_interrupted()
            if poll_preview:
                poll_preview()

        run_output_process(command, output, check,
                           name, cwd=task, env=tela_subprocess_env(executable))
        if poll_preview:
            poll_preview(final=True)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return output


def _components_to_file(components, path):
    """Lossless RGB and floating-point PCM for connections without an original file."""
    import av

    frames = components.images
    rate = Fraction(components.frame_rate).limit_denominator(1_000_000)
    if rate <= 0 or not len(frames):
        raise ValueError("Video conversion needs frames and a positive frame rate.")
    audio = components.audio if components.audio and components.audio["waveform"].numel() else None
    if audio is not None:
        waveform = audio["waveform"]
        layouts = {1: "mono", 2: "stereo", 6: "5.1"}
        if waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] not in layouts:
            raise ValueError("Video conversion supports one mono, stereo or 5.1 audio track.")
        hz, layout = int(audio["sample_rate"]), layouts[waveform.shape[1]]
    with av.open(str(path), "w", format="matroska") as container:
        video = container.add_stream("ffv1", rate=rate)
        video.width, video.height = frames.shape[2], frames.shape[1]
        video.pix_fmt = "bgr0"
        if audio is not None:
            sound = container.add_stream("pcm_f32le", rate=hz)
            sound.layout = layout
            cursor = 0
        for idx, tensor in enumerate(frames):
            model_management.throw_exception_if_processing_interrupted()
            pixels = tensor.detach().cpu()[..., :3].clamp(0, 1).mul(255).round().byte().contiguous().numpy()
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = idx, 1 / rate
            container.mux(video.encode(frame))
            if audio is not None:
                stop = waveform.shape[-1] if idx + 1 == len(frames) else min(
                    waveform.shape[-1], round((idx + 1) * hz / rate))
                while cursor < stop:
                    samples = waveform[0, :, cursor:min(cursor + 8192, stop)].detach().cpu().float().contiguous()
                    chunk = av.AudioFrame.from_ndarray(samples.numpy(), format="fltp", layout=layout)
                    chunk.sample_rate, chunk.pts, chunk.time_base = hz, cursor, Fraction(1, hz)
                    container.mux(sound.encode(chunk))
                    cursor += samples.shape[1]
        container.mux(video.encode())
        if audio is not None:
            container.mux(sound.encode())


def video_source(video, work):
    from comfy_api.latest import InputImpl

    if (type(video) is InputImpl.VideoFromFile and hasattr(video, "get_active_trim_window")
            and hasattr(video, "get_active_crop_rect") and not any(video.get_active_trim_window())
            and video.get_active_crop_rect() is None):
        source = video.get_stream_source()
        if isinstance(source, (str, Path)) and Path(source).is_file():
            return Path(source).resolve()
        if isinstance(source, BytesIO):
            target = work / "source.mp4"
            with target.open("wb") as stream:
                shutil.copyfileobj(source, stream)
            source.seek(0)
            return target
    target = work / "source.mkv"
    _components_to_file(video.get_components(), target)
    return target


def shown_turn(frame):
    """What a player does with a tagged frame: swap the sides, then mirror left and right, and top and bottom."""
    if not frame.rotation:  # Side data is read only when needed. PyAV 18 crashes on that of some PNG clips.
        return False, False, False
    try:
        a, b, _, c, d, *_ = struct.unpack("9i", frame.side_data["DISPLAYMATRIX"])
    except ValueError:  # PyAV 18 refuses side data that it cannot name, such as the EXIF of a JPEG frame.
        turns = {90: (True, False, True), 180: (False, True, True), 270: (True, True, False)}
        return turns.get(frame.rotation % 360, (False, False, False))
    return (True, c < 0, b < 0) if frame.rotation % 180 == 90 else (False, a < 0, d < 0)


def upright_clip(source, work):
    """The same file, or an upright copy of a phone clip that a rotation tag turns by 90 or 270 degrees.

    Tela pairs the stored width and height with frames that FFmpeg has already turned by the tag.
    """
    import av

    first = None
    try:
        with av.open(str(source)) as clip:
            picture = clip.streams.video[0]
            if picture.codec_context is not None:  # PyAV 18 crashes without a decoder.
                first = next(clip.decode(picture), None)
    except Exception as error:  # PyAV refuses some files that FFmpeg reads. Tela reports what is wrong with the others.
        logger.warning("[Mie-Tela] Could not look for a rotation tag in %s: %s", Path(source).name, error)
    if first is None or first.rotation % 180 != 90:
        return source

    target = work / "upright.mkv"
    logger.info("[Mie-Tela] Writing an upright copy of %s for Tela.", Path(source).name)
    # One frame at a time. Six seconds of 1080p at 60 fps take 9 GB as an IMAGE batch.
    with av.open(str(source)) as clip, av.open(str(target), "w", format="matroska") as container:
        picture = clip.streams.video[0]
        picture.codec_context.thread_type = "AUTO"
        video = container.add_stream("ffv1", rate=picture.average_rate)
        encoder = video.codec_context
        encoder.width, encoder.height, encoder.pix_fmt = first.height, first.width, "bgr0"
        sounds = [stream for stream in clip.streams.audio if stream.codec_context is not None][:1]
        for sound in sounds:
            audio = container.add_stream("pcm_f32le", rate=sound.codec_context.sample_rate)
            audio.codec_context.layout = sound.codec_context.layout
        # FFmpeg's filter for the tag: 0 swaps the axes, 1 also mirrors left and right, 2 top and bottom, 3 both.
        _, across, down = shown_turn(first)
        turn = av.filter.Graph()
        turn.link_nodes(turn.add_buffer(template=first), turn.add("transpose", str(across + 2 * down)),
                        turn.add("format", "bgr0"), turn.add("buffersink")).configure()
        count, cursor = 0, None
        for packet in clip.demux(picture, *sounds):
            model_management.throw_exception_if_processing_interrupted()
            try:
                frames = packet.decode()
            except av.error.FFmpegError:
                continue  # FFmpeg also skips damaged data.
            for frame in frames:
                if packet.stream is picture:
                    turn.push(frame)
                    frame = turn.pull()
                    frame.pts, frame.time_base = count, 1 / picture.average_rate
                    container.mux(video.encode(frame))
                    count += 1
                else:
                    if cursor is None:  # The copy starts with the first picture. The sound keeps its distance to it.
                        cursor = round(((frame.time or 0) - (first.time or 0)) * frame.sample_rate)
                    if cursor >= 0:
                        frame.pts, frame.time_base = cursor, Fraction(1, frame.sample_rate)
                        container.mux(audio.encode(frame))
                    cursor += frame.samples
        container.mux(video.encode())
        if sounds:
            container.mux(audio.encode())
    return target


def has_sound(source):
    """Whether a clip has an audio track. True as well for a file that PyAV refuses, which only Tela can judge."""
    import av

    try:
        with av.open(str(source)) as clip:
            return bool(clip.streams.audio)
    except Exception:  # upright_clip() has already logged it.
        return True


def upright_video_source(video, work):
    """video_source(), with the frames of a phone clip stored the way they are shown."""
    return upright_clip(video_source(video, work), work)


def video_output(path):
    from comfy_api.latest import InputImpl

    return io.NodeOutput(InputImpl.VideoFromFile(str(path)))
