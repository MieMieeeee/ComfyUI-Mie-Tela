from comfy_api.latest import ComfyExtension

from .image_node import TelaImage
from .latent_node import TelaPikaLatent
from .nodes import TelaAddLoRA, TelaRender
from .refine_node import TelaRefineLatent
from .runtime_node import TelaCheckRuntime, register_routes
from .residency import register_lifecycle
from .sampler_node import TelaFL2VASampler, TelaH3Sampler, TelaRef2VASampler
from .sampler_v2 import (
    TelaFL2VAReferences, TelaFL2VASamplerV2, TelaH3Models, TelaPreviewSettings, TelaRef2VAReferences,
    TelaRef2VASamplerV2, TelaRuntimeSettings, TelaWindowSettings,
)

WEB_DIRECTORY = "./js"


class TelaExtension(ComfyExtension):
    async def on_load(self):
        from server import PromptServer

        register_routes()
        if PromptServer.instance is not None:
            register_lifecycle(PromptServer.instance)

    async def get_node_list(self):
        return [TelaFL2VASampler, TelaRef2VASampler, TelaCheckRuntime, TelaAddLoRA,
                TelaRender, TelaH3Sampler, TelaPikaLatent, TelaRefineLatent, TelaImage,
                TelaFL2VASamplerV2, TelaRef2VASamplerV2, TelaH3Models,
                TelaRuntimeSettings, TelaWindowSettings, TelaPreviewSettings, TelaFL2VAReferences, TelaRef2VAReferences]


async def comfy_entrypoint():
    return TelaExtension()
