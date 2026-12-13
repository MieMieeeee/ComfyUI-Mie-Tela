"""Post-decode IMAGE filters. No Tela session or model files are needed."""

import torch
import torch.nn.functional as F
from comfy import model_management, utils
from comfy_api.latest import io


CATEGORY = "Mie/Tela/Post-processing"


def _validate(images, name):
    if images.ndim != 4 or images.shape[-1] not in (3, 4) or not images.numel() or not images.is_floating_point():
        raise ValueError(f"{name} needs a non-empty RGB or RGBA IMAGE batch [frames, height, width, channels].")


def _chunks(images):
    # Limit floating-point work buffers, even on a long clip. Never evict a resident model.
    device = images.device
    if device.type == "cpu" and torch.cuda.is_available():
        candidate = model_management.get_torch_device()
        if candidate.type == "cuda" and model_management.get_free_memory(candidate) > 512 * 1024**2:
            device = candidate
    pixels = images.shape[1] * images.shape[2]
    size = min(16, max(1, 2_097_152 // pixels))
    if device.type == "cuda" and images.device.type == "cpu" and pixels > 4_194_304:
        device = images.device
    for start in range(0, len(images), size):
        model_management.throw_exception_if_processing_interrupted()
        end = min(len(images), start + size)
        yield slice(start, end), images[start:end, ..., :3].to(device=device, dtype=torch.float32)


def _measure(images, detect_cuts):
    # Each frame contributes equally. Keep only a thumbnail across chunk boundaries.
    moments, boundaries = [], [0]
    previous = None
    for span, rgb in _chunks(images):
        small = F.adaptive_avg_pool2d(rgb.movedim(-1, 1), (48, 48))
        std, mean = torch.std_mean(small, dim=(2, 3), unbiased=False)
        moments.append(torch.cat((mean, std), dim=1).cpu())
        if detect_cuts:
            seq = small if previous is None else torch.cat((previous, small))
            offset = span.start + int(previous is None)
            distance = (seq[1:] - seq[:-1]).abs().mean(dim=(1, 2, 3))
            boundaries.extend(offset + i for i in torch.where(distance > .22)[0].tolist())
            previous = small[-1:].clone()
    boundaries.append(len(images))
    return torch.cat(moments), boundaries


def _corrections(moments, boundaries, reference, reference_frames, radius, strength):
    # Compute one affine RGB transform per frame. Only the statistics are smoothed.
    scale = torch.ones_like(moments[:, :3])
    bias = torch.zeros_like(scale)
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        shot = moments[start:end]
        protected = 0 if reference is not None else min(reference_frames, max(1, len(shot) // 2))
        target = reference if reference is not None else shot[:protected].mean(0)
        t = torch.arange(len(shot))
        lo, hi = (t - radius).clamp_min(0), (t + radius + 1).clamp_max(len(shot))
        sums = F.pad(shot.double().cumsum(0), (0, 0, 1, 0))
        avg = ((sums[hi] - sums[lo]) / (hi - lo)[:, None]).float()
        # Regularize nearly flat channels and bound the correction for intentional lighting changes.
        gain = ((target[3:] + .025) / (avg[:, 3:] + .025)).clamp(.8, 1.25)
        shift = (target[:3] - avg[:, :3]).clamp(-.12, .12)
        weight = strength
        if protected:
            ramp = ((t - protected + 1) / (radius + 1)).clamp(0, 1)
            weight = strength * ramp[:, None]
        delta = (gain - 1) * weight
        scale[start:end] += delta
        bias[start:end] = shift * weight - avg[:, :3] * delta
    return scale, bias


def _apply(images, transform):
    out = torch.empty_like(images)
    if images.shape[-1] == 4:
        out[..., 3].copy_(images[..., 3])
    progress = utils.ProgressBar(len(images))
    for span, rgb in _chunks(images):
        out[span, ..., :3].copy_(transform(span, rgb).clamp_(0, 1))
        progress.update(span.stop - span.start)
    return out


class TelaColorMatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaColorMatch", display_name="Tela Color Match 🐑", category=CATEGORY,
            description="Reduce gradual color drift in decoded frames. 在解码后缓解连续画面的色彩漂移。",
            inputs=[
                io.Image.Input("images", tooltip="One chronological batch. 按时间顺序输入整段画面。"),
                io.Float.Input("strength", default=.5, min=0., max=1., step=.05,
                               tooltip="0 bypasses correction. 0 为关闭，光线变化明显时请降低强度。"),
                io.Int.Input("reference_frames", default=12, min=1, max=240,
                             tooltip="Average this many opening frames. Without a reference, protect at most half "
                                     "of each shot. 参考开头帧数，未外接参考图时最多保留每个镜头的前半段。"),
                io.Int.Input("smoothing", default=12, min=0, max=120,
                             tooltip="Radius in frames for smoothing statistics, not pixels. 平滑半径，单位为帧。"),
                io.Boolean.Input("detect_cuts", default=True,
                                 tooltip="Reset smoothing and automatic reference at strong cuts. "
                                         "明显切镜时重置平滑和自动参考，外接参考图始终有效。"),
                io.Image.Input("reference", optional=True, tooltip="Optional still or reference batch for all shots. "
                              "可选，连接单图或参考批次后，全部镜头均以它为准。"),
            ], outputs=[io.Image.Output(display_name="images")],
        )

    @classmethod
    def execute(cls, images, strength=.5, reference_frames=12, smoothing=12, detect_cuts=True, reference=None):
        _validate(images, "images")
        if strength == 0 or (len(images) == 1 and reference is None):
            return io.NodeOutput(images)
        target = None
        if reference is not None:
            _validate(reference, "reference")
            target = _measure(reference[:reference_frames], False)[0].mean(0)
        moments, cuts = _measure(images, detect_cuts)
        gain, bias = _corrections(moments, cuts, target, reference_frames, smoothing, strength)

        def match(span, rgb):
            return rgb * gain[span, None, None].to(rgb.device) + bias[span, None, None].to(rgb.device)

        return io.NodeOutput(_apply(images, match))


def _soften(rgb, amount):
    # Separable Gaussian, sigma 8 pixels. Reduce the high-frequency residual.
    axis = torch.arange(-24, 25, device=rgb.device, dtype=rgb.dtype)
    weights = torch.softmax(-.5 * (axis / 8).square(), dim=0)
    kernel = weights.view(1, 1, 1, -1).expand(3, 1, 1, -1)
    base = rgb.movedim(-1, 1)
    for pad, filt in (((24, 24, 0, 0), kernel), ((0, 0, 24, 24), kernel.transpose(2, 3))):
        base = F.conv2d(F.pad(base, pad, mode="replicate"), filt, groups=3)
    return torch.lerp(rgb, base.movedim(1, -1), amount)


def _tone(rgb, strength, exposure, contrast, saturation):
    # H3 soft preset from OpenJutsu. Work in display RGB, with a Rec.709 luma mix.
    x = (rgb.clamp_min(0) * (2. ** exposure / .69)).pow(contrast) * .69
    x += (1. - x).clamp_(0, 1).square_() * .0375
    mapped = .03 + .97 * x / (x + 1.27)
    if saturation != 1:
        r, g, b = mapped.unbind(-1)
        gray = (.2126 * r + .7152 * g + .0722 * b).unsqueeze(-1)
        mapped = torch.lerp(gray, mapped, saturation)
    return torch.lerp(rgb, mapped, strength)


class TelaH3Soft(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaH3Soft", display_name="Tela H3 Soft 🐑", category=CATEGORY,
            description="Soften over-sharpened detail and roll off highlights after decoding. "
                        "解码后柔化过锐纹理，缓和高光。两个强度同时为 0 时直通。",
            inputs=[
                io.Image.Input("images"),
                io.Float.Input("detail_softening", default=.2, min=0., max=1., step=.01,
                               tooltip="0 keeps fine detail unchanged. 0 关闭细节柔化。"),
                io.Float.Input("tone_strength", default=.2, min=0., max=1., step=.01,
                               tooltip="Blend the Reinhard tone curve. 0 关闭调色，保留细节设置。"),
                io.Float.Input("exposure", default=.09, min=-5., max=5., step=.01, advanced=True,
                               tooltip="Exposure in stops for the tone curve. 调色层的曝光补偿，单位为档。"),
                io.Float.Input("contrast", default=.84, min=.01, max=3., step=.01, advanced=True,
                               tooltip="Contrast around a 0.69 pivot. 调色层对比度，支点为 0.69。"),
                io.Float.Input("saturation", default=1.05, min=0., max=3., step=.01, advanced=True,
                               tooltip="Saturation of the tone layer. 调色层饱和度。"),
            ], outputs=[io.Image.Output(display_name="images")],
        )

    @classmethod
    def execute(cls, images, detail_softening=.2, tone_strength=.2, exposure=.09, contrast=.84, saturation=1.05):
        _validate(images, "images")
        if detail_softening == 0 and tone_strength == 0:
            return io.NodeOutput(images)

        def soft(span, rgb):
            if detail_softening:
                rgb = _soften(rgb, detail_softening)
            if tone_strength:
                rgb = _tone(rgb, tone_strength, exposure, contrast, saturation)
            return rgb

        return io.NodeOutput(_apply(images, soft))
