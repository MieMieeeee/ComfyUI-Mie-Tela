from comfy_api.latest import ComfyExtension

from .color_nodes import TelaColorMatch, TelaH3Soft
from .image_node import TelaImage
from .ideogram_node import TelaIdeogramImage
from .upscaler import TelaImageUpscaler, TelaVideoUpscaler
from .viggle_node import TelaViggleRemake
from .media_v2 import (
    TelaIdeogramOptions, TelaH3ImageOptions, TelaViggleOptions, TelaUpscalerOptions,
    TelaIdeogramImageV2, TelaH3ImageV2, TelaViggleRemakeV2, TelaImageUpscalerV2, TelaVideoUpscalerV2,
)
from .latent_node import TelaPikaLatent
from .segment_node import TelaContinuationSettings, TelaDriftControl, TelaSegmentSamplerV1
from .nodes import TelaAddLoRA, TelaRender
from .refine_node import TelaRefineLatent
from .runtime_node import TelaCheckRuntime, register_routes
from .residency import register_lifecycle
from .sampler_node import TelaFL2VASampler, TelaH3Sampler, TelaRef2VASampler
from .sampler_v2 import (
    TelaNativeUpscaleSettings, TelaSpectralSettings,
    TelaFL2VAReferences, TelaFL2VASamplerV2, TelaGuidanceSettings, TelaH3Models, TelaPreviewSettings, TelaRef2VAFramePins, TelaRef2VAReferences,
    TelaJoinH3Segments, TelaPrepareContinuation, TelaRef2VASamplerV2, TelaRef2VATailPins, TelaRuntimeSettings, TelaWindowSettings,
)

WEB_DIRECTORY = "./js"


class TelaExtension(ComfyExtension):
    async def on_load(self):
        from server import PromptServer

        register_routes()
        server = getattr(PromptServer, "instance", None)
        if server is not None:
            register_lifecycle(server)

    async def get_node_list(self):
        return [TelaFL2VASampler, TelaRef2VASampler, TelaCheckRuntime, TelaAddLoRA,
                TelaRender, TelaH3Sampler, TelaPikaLatent, TelaRefineLatent, TelaImage,
                TelaFL2VASamplerV2, TelaRef2VASamplerV2, TelaH3Models,
                TelaRuntimeSettings, TelaWindowSettings, TelaPreviewSettings, TelaGuidanceSettings, TelaSpectralSettings,
                TelaFL2VAReferences,
                TelaRef2VAReferences, TelaRef2VAFramePins, TelaRef2VATailPins, TelaJoinH3Segments,
                TelaPrepareContinuation, TelaSegmentSamplerV1, TelaDriftControl,
                TelaContinuationSettings, TelaNativeUpscaleSettings, TelaColorMatch, TelaH3Soft,
                TelaIdeogramImage, TelaImageUpscaler, TelaVideoUpscaler, TelaViggleRemake,
                TelaIdeogramOptions, TelaH3ImageOptions, TelaViggleOptions, TelaUpscalerOptions,
                TelaIdeogramImageV2, TelaH3ImageV2, TelaViggleRemakeV2, TelaImageUpscalerV2, TelaVideoUpscalerV2]


async def comfy_entrypoint():
    return TelaExtension()
