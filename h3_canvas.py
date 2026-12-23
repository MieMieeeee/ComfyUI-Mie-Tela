"""H3 pixel canvases. Keep source geometry and mask timing together until execution."""
from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import shutil
from uuid import uuid4

import torch
from comfy import model_management
from comfy_api.latest import io
from PIL import Image

from .cli_media import shown_turn, upright_clip

CanvasInput = io.Custom("MIE_TELA_H3_CANVAS")
PAD = "Pad Last Frame & Trim"


def geometry(width, height, frames, *, still=False, policy="Strict"):
    if min(width, height) < 32 or width % 32 or height % 32:
        raise ValueError(f"H3 needs width and height divisible by 32. Resize the source and mask together ({width}×{height}).")
    if still:
        if frames != 1:
            raise ValueError("H3 Image needs exactly one canvas image.")
    elif frames < 2:
        raise ValueError("Use H3 Image for a single image or provide a video canvas.")
    elif frames < 5 or (frames - 5) % 17:
        if policy != PAD:
            raise ValueError(f"H3 needs 5 + 17 × n frames, got {frames}. Choose {PAD} on a video canvas or change Length.")
        frames = 5 + max(0, (frames - 5 + 16) // 17) * 17
    return width, height, frames


def empty_samples(size):
    width, height, frames = size
    # Empty generation only reads the shape and checks for nonzero values.
    return {"samples": torch.zeros(1).expand(1, 24, 2 + 5 * ((frames - 5) // 17), height // 16, width // 16)}


def original_file(video):
    from comfy_api.latest import InputImpl

    if (type(video) is InputImpl.VideoFromFile and hasattr(video, "get_active_trim_window")
            and hasattr(video, "get_active_crop_rect") and not any(video.get_active_trim_window())
            and video.get_active_crop_rect() is None):
        path = video.get_stream_source()
        if isinstance(path, (str, Path)) and Path(path).is_file():
            return Path(path).resolve()
    return None


def video_size(path):
    """Width and height as shown, and the number of frames."""
    import av

    with av.open(str(path)) as container:
        video = container.streams.video[0]
        if video.average_rate and abs(float(video.average_rate) - 24) > 0.01:
            raise ValueError("Convert the canvas video to constant 24 fps first.")
        count = 0
        for frame in container.decode(video):
            model_management.throw_exception_if_processing_interrupted()
            if frame.pts is None:
                raise ValueError("Canvas needs video timestamps. Convert to constant 24 fps first.")
            if count == 0:
                start = frame.pts * frame.time_base
                width, height = frame.width, frame.height
                turned = frame.rotation % 180 == 90
            if (abs(frame.pts * frame.time_base - start - Fraction(count, 24)) > Fraction(1, 1000)
                    or (frame.width, frame.height) != (width, height)):
                raise ValueError("Convert the canvas video to constant 24 fps and a fixed size before editing.")
            count += 1
        if not count:
            raise ValueError("Canvas video contains no frames.")
        return (height, width, count) if turned else (width, height, count)


def shown_pixels(frame, turn):
    """The RGB picture that a player shows. PyAV leaves the rotation tag of a phone clip to the caller."""
    pixels = frame.to_ndarray(format="rgb24")
    if not any(turn):
        return pixels
    swapped, across, down = turn
    if swapped:
        pixels = pixels.swapaxes(0, 1)
    return pixels[::-1 if down else 1, ::-1 if across else 1].copy()


def file_frames(path):
    import av

    turn = None
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            model_management.throw_exception_if_processing_interrupted()
            turn = turn or shown_turn(frame)  # H.264 can carry the tag in the first frame only. It counts for the clip.
            yield torch.from_numpy(shown_pixels(frame, turn)).float().div_(255)


def rgb8(frame):
    if frame.ndim == 2:
        frame = frame.unsqueeze(-1).expand(-1, -1, 3)
    return frame[..., :3].detach().cpu().clamp(0, 1).mul(255).round().byte().contiguous().numpy()


def write_frames(path, frames, count):
    """Encode one RGB frame at a time, including exact gray mask values."""
    import av

    it = iter(frames)
    first = next(it)
    if count == 1:
        Image.fromarray(rgb8(first)).save(path)
        return
    with av.open(str(path), "w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=24)
        stream.height, stream.width = first.shape[:2]
        stream.pix_fmt = "bgr0"
        frame = first
        for index in range(count):
            model_management.throw_exception_if_processing_interrupted()
            if index:
                frame = next(it, frame)
            raw = av.VideoFrame.from_ndarray(rgb8(frame), format="rgb24")
            raw.pts, raw.time_base = index, Fraction(1, 24)
            container.mux(stream.encode(raw))
        container.mux(stream.encode())


@dataclass(frozen=True)
class Canvas:
    source: object
    mask: object
    size: tuple
    valid: int
    denoise: float
    diff_diffusion: str
    facefix: bool
    invert: bool
    grow: int
    feather: int
    facefix_megapixels: float = 0.0

    def options(self, work):
        # Tela may invoke FFmpeg through a Windows ANSI path. Use unique ASCII
        # names relative to the worker's task directory, even for Unicode inputs.
        name = uuid4().hex
        frames = self.size[2]
        if isinstance(self.source, Path) and self.valid == frames:
            clip = upright_clip(self.source, work)
            source = name + clip.suffix
            if clip is not self.source:
                clip.rename(work / source)
            elif str(clip).isascii():
                source = str(clip)
            else:
                shutil.copyfile(clip, work / source)
        else:
            source = name + (".png" if frames == 1 else ".mkv")
            images = file_frames(self.source) if isinstance(self.source, Path) else self.source
            write_frames(work / source, images, frames)
        opts = {"canvas": source, "denoise": str(self.denoise), "diff-diffusion": self.diff_diffusion}
        if self.mask is not None:
            count = 1 if len(self.mask) == 1 else frames
            mask = name + ("-mask.png" if count == 1 else "-mask.mkv")
            write_frames(work / mask, self.mask, count)
            opts["mask"] = (mask + (":invert" if self.invert else "")
                            + (f":grow={self.grow}" if self.grow else "")
                            + (f":feather={self.feather}" if self.feather else ""))
        if self.facefix:
            opts["facefix"] = "on"
            if self.facefix_megapixels:
                opts["megapixels"] = str(self.facefix_megapixels)
        return opts


DEFAULT_DENOISE = 0.30


class TelaH3Canvas(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaH3Canvas", display_name="Tela H3 Canvas 🐑", category="Mie/Tela",
            description="Pixel editing for H3 Image and V2 video samplers. Outputs are composited frames, not latents.",
            inputs=[
                io.MultiType.Input("source", types=[io.Video, io.Image], tooltip="One image or 24 fps frames. Match the mask size."),
                io.Mask.Input("mask", optional=True, tooltip="White edits, black protects. Use one mask or one per frame."),
                io.Float.Input("denoise", default=DEFAULT_DENOISE, min=0.01, max=1., step=0.01,
                               tooltip="Starting sigma. For FaceFix with Pika 6, 0.30 runs one interval. 0.50 runs two and 0.65 runs three."),
                io.Combo.Input("diff_diffusion", options=["auto", "on", "off"]),
                io.Boolean.Input("facefix", default=False, tooltip="Render a fixed crop around the mask and blend it back."),
                io.Boolean.Input("invert", default=False, display_name="Invert Mask"),
                io.Int.Input("grow", default=0, min=0, max=4096, display_name="Grow Mask (px)"),
                io.Int.Input("feather", default=0, min=0, max=4096, display_name="Feather Mask (px)"),
                io.Combo.Input("frame_policy", options=["Strict", PAD], optional=True, advanced=True,
                               tooltip="Pad video and mask to 5 + 17n frames, then trim the result to the source length."),
                io.Float.Input("facefix_megapixels", display_name="FaceFix Megapixels", optional=True,
                               advanced=True, default=0.0, min=0.0, step=0.05,
                               tooltip="0 = Auto. Target area of the FaceFix crop only. A smaller target can "
                                       "downscale large crops. The output size stays unchanged."),
            ], outputs=[CanvasInput.Output("canvas")],
        )

    @classmethod
    def execute(cls, source, mask=None, denoise=DEFAULT_DENOISE, diff_diffusion="auto", facefix=False,
                invert=False, grow=0, feather=0, frame_policy="Strict", facefix_megapixels=0.0):
        if not facefix or facefix_megapixels is None:
            facefix_megapixels = 0.0
        elif (isinstance(facefix_megapixels, bool) or not isinstance(facefix_megapixels, (int, float))
              or not math.isfinite(facefix_megapixels) or facefix_megapixels < 0):
            raise ValueError("FaceFix Megapixels must be zero (Auto) or a positive number.")
        single = isinstance(source, torch.Tensor)
        if not single:
            path = original_file(source)
            if path:
                source = path
            else:
                components = source.get_components()
                if components.frame_rate != 24:
                    raise ValueError("Convert the canvas video to constant 24 fps first.")
                source = components.images
        if isinstance(source, Path):
            w, h, n = video_size(source)
        else:
            if source.ndim != 4 or source.shape[-1] not in (3, 4):
                raise ValueError("Canvas needs RGB or RGBA images.")
            n, h, w = source.shape[:3]
        size = geometry(w, h, n, still=single and n == 1, policy=frame_policy)
        if mask is not None:
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            if mask.ndim != 3 or mask.shape[1:] != (h, w) or len(mask) not in (1, n):
                raise ValueError(f"Canvas needs one {w}×{h} mask or {n} matching masks. Disconnect MASK for full editing.")
        return io.NodeOutput(Canvas(source, mask, size, n, denoise, diff_diffusion, facefix, invert, grow, feather,
                                    facefix_megapixels))
