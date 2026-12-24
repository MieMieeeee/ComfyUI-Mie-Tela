"""Optional single-subject FaceFix helpers. No import-time detector dependency."""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from comfy import model_management
from comfy_api.latest import io

from .h3_canvas import original_file, video_size, file_frames

Track = io.Custom("MIE_TELA_FACE_TRACK")
Detector = io.Custom("BBOX_DETECTOR")


@dataclass(frozen=True)
class FaceTrack:
    source: object
    weights: tuple
    protect: object
    size: tuple[int, int]


def _source(source):
    if not isinstance(source, torch.Tensor):
        path = original_file(source)
        if path:
            return path, video_size(path)
        components = source.get_components()
        if components.frame_rate != 24:
            raise ValueError("Use a constant 24 fps video for H3 Canvas.")
        source = components.images
    if source.ndim != 4 or source.shape[-1] not in (3, 4) or not source.numel():
        raise ValueError("Provide at least one RGB or RGBA frame.")
    n, h, w = source.shape[:3]
    return source, (w, h, n)


def _frames(source):
    return file_frames(source) if isinstance(source, Path) else iter(source)


def _matches(a, b):
    x, y, w, h = a
    u, v, s, t = b
    dx = max(0, min(x + w / 2, u + s / 2) - max(x - w / 2, u - s / 2))
    dy = max(0, min(y + h / 2, v + t / 2) - max(y - h / 2, v - t / 2))
    iou = dx * dy / (w * h + s * t - dx * dy)
    return max(w / s, s / w, h / t, t / h) < 1.65 and iou > 0.12 and math.hypot(x - u, y - v) < 0.65 * max(w, h)


def follow(detections, smoothing):
    """One continuous track. Require two hits for acquisition on video."""
    n = len(detections)
    path = [None] * n
    last = None
    for i, boxes in enumerate(detections):
        if last is not None and (len(boxes) > 1 or i - last > 3):
            break
        if len(boxes) != 1:
            continue
        box = boxes[0]
        if last is None:
            if n > 1 and (i + 1 == n or len(detections[i + 1]) != 1 or not _matches(box, detections[i + 1][0])):
                continue
        elif not _matches(path[last], box):
            continue
        elif i - last > 1 and all(not detections[j] for j in range(last + 1, i)):
            for j in range(last + 1, i):
                path[j] = path[last] + (box - path[last]) * (j - last) / (i - last)
        path[i] = box
        last = i
    r = smoothing // 2
    return [
        None if box is None else np.mean([b for b in path[max(0, i - r) : i + r + 1] if b is not None], axis=0)
        for i, box in enumerate(path)
    ]


def _resize(frame, longest):
    h, w = frame.shape[:2]
    scale = min(1.0, longest / max(h, w))
    size = (max(1, round(h * scale)), max(1, round(w * scale)))
    return F.interpolate(frame[None].movedim(-1, 1), size=size, mode="area").movedim(1, -1)[0]


def detect(frame, detector, confidence, detect_size, min_face):
    h, w = frame.shape[:2]
    small = _resize(frame, detect_size)
    sh, sw = small.shape[:2]
    segments = detector.detect(small[None], confidence, 0, 1.0)[1]
    result = []
    for seg in segments:
        x, y, right, bottom = np.clip(np.asarray(seg.bbox, dtype=float), 0, [sw, sh, sw, sh]) * [
            w / sw,
            h / sh,
            w / sw,
            h / sh,
        ]
        if np.asarray(seg.confidence).item() >= confidence and min(right - x, bottom - y) >= min_face:
            result.append(np.array([(x + right) / 2, (y + bottom) / 2, right - x, bottom - y]))
    return result


def draw_face(mask, box, margin, max_fraction, protect):
    h, w = mask.shape
    x, y, bw, bh = box
    if bw / w > max_fraction or bh / h > max_fraction:
        return False
    rx, ry = bw * (0.5 + margin), bh * (0.5 + margin)
    a, b = max(0, int(x - rx)), max(0, int(y - ry))
    c, d = min(w, math.ceil(x + rx)), min(h, math.ceil(y + ry))
    yy, xx = np.ogrid[b:d, a:c]
    region = mask[b:d, a:c]
    region.copy_(torch.from_numpy(np.clip((1 - ((yy - y) / ry) ** 2 - ((xx - x) / rx) ** 2) * 4, 0, 1)))
    # Soft protection belongs to the final blend. Only suppress completely hidden frames here.
    if protect is not None and not ((region > 0.02) & (protect[b:d, a:c] < 1)).any():
        region.zero_()
        return False
    return True


def _fade(valid):
    weights = [float(ok) for ok in valid]
    for i, ok in enumerate(valid):
        if not ok:
            for j in range(max(0, i - 2), min(len(valid), i + 3)):
                weights[j] = min(weights[j], abs(i - j) / 3)
    return tuple(weights)


class TelaFaceDetection(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaFaceDetection",
            display_name="Tela Face Detection 🐑",
            category="Mie/Tela",
            description="One continuous subject. Connect a face BBOX_DETECTOR from Impact. Tracking ends on multiple faces or three misses. No biometric identification.",
            inputs=[
                io.MultiType.Input("source", types=[io.Image, io.Video]),
                Detector.Input(
                    "detector", tooltip="Impact UltralyticsDetectorProvider, e.g. bbox/face_yolov8m.pt."
                ),
                io.Float.Input("confidence", default=0.35, min=0.01, max=1.0, step=0.01),
                io.Int.Input("min_face", default=18, min=4, max=4096, display_name="Minimum Face (px)"),
                io.Float.Input(
                    "max_fraction",
                    default=1.0,
                    min=0.1,
                    max=1.0,
                    step=0.01,
                    tooltip="Skip a face wider or taller than this fraction of the source.",
                ),
                io.Float.Input("margin", default=0.08, min=0.0, max=0.6, step=0.01),
                io.Int.Input("smoothing", default=5, min=1, max=21, step=2, advanced=True),
                io.Int.Input(
                    "detect_size",
                    default=960,
                    min=320,
                    max=4096,
                    step=32,
                    advanced=True,
                    display_name="Detection Long Edge",
                ),
                io.Mask.Input(
                    "protect",
                    optional=True,
                    tooltip="White keeps the original. Connect track to Tela Face Blend to apply protection after FaceFix.",
                ),
            ],
            outputs=[
                io.Mask.Output("mask", tooltip="Edit area before protection. Connect to H3 Canvas."),
                io.Boolean.Output("has_face"),
                io.Image.Output("preview", tooltip="Up to eight samples. Green shows the effective edit area."),
                Track.Output("track", tooltip="Original frames, fade weights and protection for Tela Face Blend."),
            ],
        )

    @classmethod
    def execute(
        cls,
        source,
        detector,
        confidence=0.35,
        min_face=18,
        max_fraction=1.0,
        margin=0.08,
        smoothing=5,
        detect_size=960,
        protect=None,
    ):
        from comfy.utils import ProgressBar

        if not callable(getattr(detector, "detect", None)):
            raise ValueError("Connect an Impact BBOX_DETECTOR with a face model.")
        source, (w, h, n) = _source(source)
        if protect is not None:
            if protect.ndim == 2:
                protect = protect.unsqueeze(0)
            if (
                protect.ndim != 3
                or len(protect) not in (1, n)
                or protect.shape[1:] != (h, w)
                or not protect.is_floating_point()
            ):
                raise ValueError(f"Protect needs one or {n} floating-point masks with size {w}x{h}.")
            protect = protect.detach().cpu()
        progress = ProgressBar(n)
        boxes = []
        thumbs = {}
        show = set(np.linspace(0, n - 1, min(n, 8), dtype=int))
        for i, frame in enumerate(_frames(source)):
            model_management.throw_exception_if_processing_interrupted()
            rgb = frame[..., :3].detach().cpu()
            boxes.append(detect(rgb, detector, confidence, detect_size, min_face))
            if i in show:
                thumbs[i] = _resize(rgb, 448)
            progress.update(1)
        if len(boxes) != n:
            raise ValueError("Video changed while detecting faces.")
        path = follow(boxes, smoothing)
        # A blank clip only needs a broadcast zero. Avoid a full-length allocation.
        mask = (
            torch.zeros((n, h, w), device="cpu")
            if any(box is not None for box in path)
            else torch.zeros((1, h, w), device="cpu").expand(n, h, w)
        )
        valid = []
        for i, box in enumerate(path):
            model_management.throw_exception_if_processing_interrupted()
            shield = protect[i % len(protect)].clamp(0, 1) if protect is not None else None
            valid.append(box is not None and draw_face(mask[i], box, margin, max_fraction, shield))
        weights = _fade(valid)
        for i, thumb in thumbs.items():
            area = mask[i] * weights[i]
            if protect is not None:
                area *= 1 - protect[i % len(protect)].clamp(0, 1)
            thumb.lerp_(thumb.new_tensor([0.05, 1.0, 0.4]), _resize(area[..., None], 448) * 0.48)
        return io.NodeOutput(
            mask, any(valid), torch.stack(list(thumbs.values())), FaceTrack(source, weights, protect, (h, w))
        )


class TelaFaceBlend(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaFaceBlend",
            display_name="Tela Face Blend 🐑",
            category="Mie/Tela",
            description="Apply protection once after FaceFix and fade near tracking gaps. Use the same source for detection and Canvas.",
            inputs=[Track.Input("track"), io.Image.Input("images")],
            outputs=[io.Image.Output("images")],
        )

    @classmethod
    def execute(cls, track, images):
        if images.shape != (len(track.weights), *track.size, 3):
            raise ValueError("FaceFix output must match the detected RGB sequence.")
        if track.protect is None and all(t == 1 for t in track.weights):
            return io.NodeOutput(images)
        out = torch.empty_like(images)
        count = 0
        for i, frame in enumerate(_frames(track.source)):
            model_management.throw_exception_if_processing_interrupted()
            if i >= len(images) or frame.shape[:2] != images.shape[1:3]:
                raise ValueError("FaceFix frame size or count differs from the tracked source.")
            base = frame[..., :3].to(images)
            weight = track.weights[i]
            if weight == 0:
                out[i].copy_(base)
            elif track.protect is None:
                torch.lerp(base, images[i], weight, out=out[i])
            else:
                shield = track.protect[i % len(track.protect)].to(images).clamp(0, 1)
                alpha = weight * (1 - shield[..., None])
                out[i].copy_(torch.where(alpha == 0, base, torch.lerp(base, images[i], alpha)))
            count += 1
        if count != len(images):
            raise ValueError("Original video frame count changed.")
        return io.NodeOutput(out)
