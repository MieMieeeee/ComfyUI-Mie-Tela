"""Composable MIE_TELA_OPTIONS for file-based renders. No extra socket types."""

from comfy_api.latest import io

from .ideogram_node import TelaIdeogramImage
from .image_node import TelaImage
from .nodes import TelaRuntimeNode
from .sampler_node import effective_vram_budget
from .sampler_v2 import TelaOptions, settings_schema
from .upscaler import TelaImageUpscaler, TelaVideoUpscaler
from .viggle_node import TelaViggleRemake


class MediaOptions(io.ComfyNode):
    """Share the same selectors and defaults as the original standalone nodes."""

    @classmethod
    def define_schema(cls):
        inputs = [p for p in cls.source.define_schema().inputs if p.id in cls.fields]
        return settings_schema(cls.node_id, cls.title, inputs)

    @classmethod
    def execute(cls, options=None, **settings):
        # Keep model-specific keys out of Runtime Settings. Last model selection wins.
        return io.NodeOutput({**(options or {}), "media": (cls.node_id, settings)})


class TelaIdeogramOptions(MediaOptions):
    node_id = "MieTelaIdeogramOptions"
    title = "Tela Ideogram Options"
    source = TelaIdeogramImage
    fields = {"checkpoint", "text_encoder", "vae", "snapback", "lora_stack"}


class TelaH3ImageOptions(MediaOptions):
    node_id = "MieTelaH3ImageOptions"
    title = "Tela H3 Image Options"
    source = TelaImage
    fields = {"checkpoint", "text_encoder", "video_vae", "image_vae", "lora_stack"}


class TelaViggleOptions(MediaOptions):
    node_id = "MieTelaViggleOptions"
    title = "Tela Viggle Options"
    source = TelaViggleRemake
    fields = {"checkpoint", "text_encoder", "video_vae", "audio_vae", "task_type", "pins", "knots"}


class TelaUpscalerOptions(MediaOptions):
    node_id = "MieTelaUpscalerOptions"
    title = "Tela Upscaler Options"
    source = TelaImageUpscaler
    fields = {"upscaler", "decoder", "scale", "quant", "seed", "family"}


class MediaRender(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        base = cls.source.define_schema()
        inputs = [p for p in base.inputs if p.id not in cls.config.fields and p.id != "vram_budget"]
        return io.Schema(
            node_id=base.node_id + "V2", display_name=cls.title + " V2 🐑", category=base.category,
            description=base.description, not_idempotent=base.not_idempotent,
            inputs=[TelaOptions.Input("options", tooltip=f"Connect {cls.config.title}. "
                                      "Chain Tela Runtime Settings for VRAM, RAM or GPU limits."), *inputs],
            outputs=base.outputs,
        )

    @classmethod
    def execute(cls, options, **inputs):
        settings = dict(options)
        kind, model = settings.pop("media", (None, None))
        if kind != cls.config.node_id:
            raise ValueError(f"Connect {cls.config.title} to {cls.title} V2. "
                             "You can chain Tela Runtime Settings before or after it.")
        if not model.keys() <= cls.config.fields:
            raise ValueError(f"Invalid fields in {cls.config.title}.")
        default = "8gb" if cls.source is TelaImage else "auto"
        budget = effective_vram_budget(settings.pop("vram_budget", default), settings.pop("custom_vram_budget", ""))
        return cls.source.execute(**model, **inputs, vram_budget=budget, runtime_options=settings)


class TelaIdeogramImageV2(MediaRender):
    title = "Tela Ideogram Image"
    source = TelaIdeogramImage
    config = TelaIdeogramOptions


class TelaH3ImageV2(MediaRender):
    title = "Tela H3 Image"
    source = TelaImage
    config = TelaH3ImageOptions


class TelaImageUpscalerV2(MediaRender):
    title = "Tela Image Upscaler"
    source = TelaImageUpscaler
    config = TelaUpscalerOptions


class TelaVideoUpscalerV2(MediaRender):
    title = "Tela Video Upscaler"
    source = TelaVideoUpscaler
    config = TelaUpscalerOptions


class TelaViggleRemakeV2(MediaRender):
    title = "Tela Viggle Remake"
    source = TelaViggleRemake
    config = TelaViggleOptions
