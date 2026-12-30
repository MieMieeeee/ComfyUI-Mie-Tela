"""Tela Extend Settings: lock the head or tail of a clip as the --extend continuation anchor of a V2 sampler."""
from fractions import Fraction
import logging
import math

import torch
from comfy_api.latest import InputImpl, Types, io
from safetensors.torch import save_file

from .backend import H3_FPS, allocate_comfy_task_directory, reference_frame_indices
from .cli_media import _components_to_file
from .refine_request import matches_audio_grid, split_latents, video_geometry
from .sampler_v2 import settings_schema

logger = logging.getLogger(__name__)

ANCHOR_ENDS = ["tail", "head"]
ANCHOR_CLIP = "anchor.mkv"
ANCHOR_LATENT = "anchor.safetensors"


def on_frame_grid(frames):
    return type(frames) is int and frames >= 5 and (frames - 5) % 17 == 0


def validate_anchor_settings(anchor, frames, at, include_audio, soft):
    """Check API values the way the widgets constrain them, with the fix in the message."""
    if anchor not in ANCHOR_ENDS:
        raise ValueError("anchor must be tail or head.")
    if not on_frame_grid(frames):
        raise ValueError("frames must be 5, 22, 39, 56... (17 × n + 5).")
    if type(at) is not int:
        raise ValueError("at must be an integer output frame index. Negative values count from the end of the video.")
    for name, value in (("include_audio", include_audio), ("soft", soft)):
        if type(value) is not bool:
            raise ValueError(f"{name} must be true or false.")


def seek_audio_start(source, start):
    """PCM origin after seeking, or None when we cannot use a fast tail cut.

    It seeks to this time. In MPEG-TS, and in some MP4 files with B-frames, the first keyframe after the seek can lie
    behind it. ComfyUI then leaves out the pictures before the keyframe, but not the sound. It also misreads the time of
    sound that it has to convert, such as FLAC in MKV. Neither raises an error, but the anchor would be out of sync.
    """
    import av

    with av.open(source.get_stream_source()) as clip:
        video, tracks = clip.streams.video[0], [track for track in clip.streams.audio if track.codec_context]
        # A whole read strips initial gaps. Allow sub-frame muxer offsets (e.g. AAC in MKV).
        if len(tracks) > 1 or any(abs((s.start_time or 0) * s.time_base) >= 1 / H3_FPS for s in (video, *tracks)):
            return None
        if any(track.codec_context.format.name != "fltp" and track.time_base * track.codec_context.sample_rate != 1
               for track in tracks):
            return None
        origin = start
        latest = {video.index: start, **{track.index: start + 1 / H3_FPS for track in tracks}}
        try:
            clip.seek(int(start / video.time_base), stream=video)
            for packet in clip.demux(video, *tracks):
                if not packet.size or packet.stream.index not in latest:
                    continue
                if packet.stream.type == "audio":
                    # AAC priming may consume a whole packet. Only a decoded frame has a usable PCM origin.
                    decoded = packet.decode()
                    if not decoded:
                        continue
                    first = decoded[0]
                    if first.pts is None or first.time is None or first.time > latest.pop(packet.stream.index):
                        return None
                    origin = max(origin, first.time)
                    if not latest:
                        break
                    continue
                limit = int(latest.pop(packet.stream.index) / packet.time_base)
                if packet.pts is None or packet.pts > limit or (packet.stream.index == video.index and not packet.is_keyframe):
                    return None
                if not latest:
                    break
        except av.error.FFmpegError:  # Some files refuse a seek to a time before their first keyframe.
            return None
        return origin if video.index not in latest else None


def anchor_part(source, frames, anchor):
    """The part of an untrimmed clip file that holds the anchor, so that a few frames do not decode minutes of video.

    Return the source frame offset and PCM origin separately. The two clocks need not start together.
    """
    if (type(source) is not InputImpl.VideoFromFile or not hasattr(source, "get_active_trim_window")
            or any(source.get_active_trim_window())):
        return source, 0, 0.0
    seconds, rate = math.ceil(frames / H3_FPS) + 1, source.get_frame_rate()
    if anchor == "head":
        return source.as_trimmed(0.0, seconds + 1, strict_duration=False), 0, 0.0
    second = int(source.get_frame_count() / rate) - seconds
    # ComfyUI cuts the sound at this time and the pictures at the next frame. At 29.97 fps that is up to a frame later.
    # It rounds the time down to the clock of the file, which counts frames in AVI, hence the tenth of a microsecond.
    offset = math.ceil(second * rate)
    start = float(offset / rate) + 1e-7
    origin = seek_audio_start(source, start) if second > 0 else None
    if origin is None:
        return source, 0, 0.0
    return source.as_trimmed(start, 0, strict_duration=False), offset, origin


def clip_components(source, audio=None):
    """Frames, frame rate and soundtrack of a VIDEO or IMAGE batch. A connected AUDIO replaces the clip's own track."""
    if isinstance(source, torch.Tensor):
        images, rate, track = source, Fraction(H3_FPS), audio
    else:
        components = source.get_components()
        images, rate = components.images, components.frame_rate
        track = audio if audio is not None else components.audio
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or not len(images) or images.shape[-1] not in (3, 4):
        raise ValueError("Tela Extend needs a VIDEO or an IMAGE batch with at least one frame.")
    fps = float(rate)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("The extend source needs a positive frame rate.")
    return images, fps, track


def anchor_plan(count, fps, frames, anchor, offset=0):
    """24 fps source indices of the anchor, and its start frame.

    Tela reads a clip from its first frame, so a tail anchor is cut out of the source here, on the same 24 fps
    picks the guide-video path uses.
    """
    # Resample on the original timeline. Rounding the shorter duration separately changes
    # the phase at fractional rates and can lose the final source frame.
    total = count + offset
    indices = range(total) if fps == H3_FPS else reference_frame_indices(total, fps)
    if len(indices) < frames:
        raise ValueError(f"The extend source has {len(indices)} frames at 24 fps, fewer than the {frames}-frame anchor. "
                         "Lower frames or use a longer clip.")
    start = 0 if anchor == "head" else len(indices) - frames
    picks = [i - offset for i in indices[start:start + frames]]
    if picks[0] < 0:
        raise ValueError("The seek skipped part of the requested anchor.")
    return picks, start


def read_anchor(source, audio, frames, anchor, offset=0):
    """clip_components() and anchor_plan() of one source."""
    images, fps, track = clip_components(source, audio)
    return images, fps, track, *anchor_plan(len(images), fps, frames, anchor, offset)


def audio_slice(track, start, count, origin=0.0):
    """The soundtrack of `count` 24 fps frames from frame `start`, or None when the track ends before them."""
    if track is None:
        return None
    rate, wave = int(track["sample_rate"]), track["waveform"]
    skipped = int(origin * rate + 1e-6)
    first = max(0, round(start * rate / H3_FPS) - skipped)
    last = min(wave.shape[-1], round((start + count) * rate / H3_FPS) - skipped)
    if rate <= 0 or last <= first:
        return None
    wave = wave[..., first:last]
    if wave.shape[1] == 1:  # FFmpeg would make a mono track 3 dB quieter for Tela.
        wave = wave.expand(-1, 2, -1)
    return {"waveform": wave.contiguous(), "sample_rate": rate}


def write_latent(samples, frames, anchor, include_audio):
    """The whole latent in Tela's file format, because Tela cuts the anchor out of it. Return its path and tensor names."""
    video, audio = split_latents(samples)
    count = video_geometry(video)[2]
    anchor_plan(count, H3_FPS, frames, anchor)  # Tela would lock fewer frames without an error.
    tensors = {"video": video}
    if audio is not None and include_audio:
        if anchor == "tail" and not matches_audio_grid(audio, count):
            raise ValueError("The picture and the sound of this LATENT have different lengths, so Tela would lock the wrong "
                             "part of the sound. Combine the two latents of the same segment, or turn off Include Audio.")
        tensors["audio"] = audio
    path = allocate_comfy_task_directory("mie-tela-extend-") / ANCHOR_LATENT
    save_file({name: tensor[0].detach().to("cpu", torch.float32).contiguous() for name, tensor in tensors.items()},
              path, metadata={"format": "tela_av_latent_v1", "family": "h3"})
    return path, tensors.keys()


def add_anchor(options, **spec):
    """--extend is repeatable: each chained node adds its anchor."""
    options = options or {}
    return io.NodeOutput({**options, "extend": [*(options.get("extend") or ()), spec]})


class TelaExtendSettings(io.ComfyNode):
    """Pass the anchor clip and its lock settings to the V2 samplers through the options chain."""

    @classmethod
    def define_schema(cls):
        schema = settings_schema("MieTelaExtendSettings", "Tela Extend Settings", [
            io.MultiType.Input("source", types=[io.Video, io.Image, io.Latent], display_name="Source",
                               tooltip="The clip to continue: a VIDEO, an IMAGE batch at 24 fps with the optional AUDIO, or a "
                                       "sampler's LATENT, which needs no decoding. A LATENT needs Tela v0.6.1 or newer and the width and "
                                       "height of the new video. AV Latent also brings the sound, which lines up exactly when "
                                       "the source has 90, 141, 192, 243… frames (51 × n + 39)."),
            io.Audio.Input("audio", optional=True,
                           tooltip="Soundtrack of an IMAGE batch. When connected, it also replaces a VIDEO's own track. "
                                   "Leave it empty for a LATENT."),
            io.Combo.Input("anchor", options=ANCHOR_ENDS, default="tail",
                           tooltip="Which end of the source Tela locks. tail continues the clip; head leads into it."),
            io.Int.Input("frames", default=39, min=5, max=4096, step=17,
                         tooltip="Anchor length, 17 × n + 5 frames at 24 fps. To lock the soundtrack too, Tela needs 39, "
                                 "90, 141… frames."),
            io.Int.Input("at", default=0, min=-4096, max=4096,
                         tooltip="Output frame where the anchor starts; negative counts from the end. Tela reports lengths "
                                 "and offsets that a locked anchor cannot take."),
            io.Boolean.Input("include_audio", display_name="Include Audio", default=True,
                             tooltip="Lock the anchor's soundtrack together with its frames."),
            io.Boolean.Input("soft", default=False,
                             tooltip="Guide the frames instead of locking them. Allows any offset, native upscale and an H3 "
                                     "Canvas without FaceFix. With a LATENT, native upscale works only as upscale_only or "
                                     "same_size."),
        ])
        schema.description = ("Continue a clip with Tela's --extend: a V2 sampler's video from empty latent locks the anchor "
                              "frames at the output frame set by at, or with soft only follows them. Chain several nodes for "
                              "more than one anchor, for example the tail of one clip at frame 0 and the head of another at "
                              "the end. Requires Tela v0.5.22 or newer. A LATENT requires v0.6.1 or newer.")
        return schema

    @classmethod
    def execute(cls, source, anchor="tail", frames=39, at=0, include_audio=True, soft=False, audio=None, options=None):
        validate_anchor_settings(anchor, frames, at, include_audio, soft)
        if isinstance(source, dict):
            if audio is not None:
                raise ValueError("Tela Extend Settings takes AUDIO only with a VIDEO or IMAGE source. Disconnect it and use "
                                 "AV Latent, which brings its own sound.")
            clip, tensors = write_latent(source, frames, anchor, include_audio)
            logger.info("[Mie-Tela] Extend anchor: %d frames from the %s of the latent%s.",
                        frames, anchor, " with audio" if "audio" in tensors else "")
            return add_anchor(options, clip=str(clip), frames=frames, at=at, include_audio=include_audio, soft=soft,
                              anchor=anchor)
        # A connected AUDIO belongs to the whole clip.
        part, offset, origin = anchor_part(source, frames, anchor) if audio is None else (source, 0, 0.0)
        try:
            images, fps, track, indices, start = read_anchor(part, audio, frames, anchor, offset)
        except ValueError:
            if part is source:
                raise
            # A losslessly cut file counts hidden frames, and some clocks start late. The whole clip is always right.
            images, fps, track, indices, start = read_anchor(source, audio, frames, anchor)
            origin = 0.0
        anchor_audio = audio_slice(track, start, frames, origin) if include_audio else None
        clip = allocate_comfy_task_directory("mie-tela-extend-") / ANCHOR_CLIP
        _components_to_file(Types.VideoComponents(images=images[indices], frame_rate=Fraction(H3_FPS), audio=anchor_audio),
                            clip)
        logger.info("[Mie-Tela] Extend anchor: %d frames from the %s of the source at %g fps%s.",
                    frames, anchor, fps, " with audio" if anchor_audio is not None else "")
        return add_anchor(options, clip=str(clip), frames=frames, at=at, include_audio=include_audio, soft=soft)
