"""Socket-based Tela samplers and composable settings for H3 workflows."""

from comfy_api.latest import io

from .latent_worker import PREVIEW_DEFAULTS, TAEH3_NAME
from .nodes import TelaLoRAStack, TelaRuntimeNode, ref2va_inputs
from .refine_request import AUDIO_SHIFT
from .sampler_node import (
    ATTENTION_MODES, BASE_VRAM_BUDGETS, additional_reference_audio_input,
    model_weight_inputs, persona_pack_input, ref2va_frame_inputs, residency_input, sample_h3, sampler_output_ports,
)

TelaModel = io.Custom("MIE_TELA_MODEL")
TelaOptions = io.Custom("MIE_TELA_OPTIONS")
FL2VAReferences = io.Custom("MIE_TELA_FL2VA_REFERENCES")
Ref2VAReferences = io.Custom("MIE_TELA_REF2VA_REFERENCES")

CATEGORY = "Mie/Tela"
SETTINGS = f"{CATEGORY}/Settings"
DEFAULT_SAMPLING = dict(start_from="empty latent", sampler="euler", steps=6, denoise=1.0, seed=66)


class TelaH3Models(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaH3Models", display_name="Tela H3 Models 🐑", category=CATEGORY,
            description="Choose the FL2VA or Ref2VA main model that matches the connected sampler, "
                        "the Qwen3-VL 32B text encoder, and the separate H3 video and audio VAEs.",
            inputs=[*model_weight_inputs(show_model_types=True), TelaLoRAStack.Input("lora_stack", optional=True)],
            outputs=[TelaModel.Output("model")],
        )

    @classmethod
    def execute(cls, checkpoint, text_encoder, video_vae, audio_vae, lora_stack=None):
        return io.NodeOutput(dict(checkpoint=checkpoint, text_encoder=text_encoder,
                                  video_vae=video_vae, audio_vae=audio_vae, lora_stack=lora_stack))


def settings_schema(node_id, title, inputs):
    return io.Schema(
        node_id=node_id, display_name=f"{title} 🐑", category=SETTINGS,
        inputs=[*inputs, TelaOptions.Input("options", optional=True,
                                          tooltip="Chain settings from another Tela settings node.")],
        outputs=[TelaOptions.Output("options")],
    )


class TelaRuntimeSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return settings_schema("MieTelaRuntimeSettings", "Tela Runtime Settings", [
            io.Combo.Input("vram_budget", display_name="VRAM Budget", options=BASE_VRAM_BUDGETS + ["24gb", "32gb"],
                           default="auto"),
            io.String.Input("custom_vram_budget", display_name="Custom VRAM Budget", default="",
                            tooltip="Optional override such as 7230mb or 24gb."),
            io.Combo.Input("attention_mode", display_name="Attention", options=list(ATTENTION_MODES), default="default"),
            io.Boolean.Input("vae_tileshare", display_name="INT8 TileShare", default=False,
                             tooltip="Use the Tela v0.4.8 TileShare decoder during first-pass generation."),
            residency_input(),
        ])

    @classmethod
    def execute(cls, options=None, **settings):
        return io.NodeOutput({**(options or {}), **settings})


class TelaWindowSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return settings_schema("MieTelaWindowSettings", "Tela Window Settings", [
            io.Boolean.Input("force_single_pass", display_name="Force Single Pass", default=False),
            io.Combo.Input("window_blend", display_name="Window Blend", options=["auto", "pin", "average", "warmup"],
                           default="auto"),
            io.Int.Input("window_frames", display_name="Window Frames", default=0, min=0, max=100000,
                         tooltip="0 lets Tela choose. Positive values set the requested context window length."),
            io.Int.Input("window_overlap", display_name="Window Overlap", default=0, min=0, max=100000,
                         tooltip="0 lets Tela choose. The engine aligns the effective overlap to the H3 time grid."),
            io.Int.Input("warmup_steps", display_name="Warm-up Steps", default=0, min=0, max=100, advanced=True,
                         tooltip="0 uses the engine default. Applies in warmup mode."),
            io.Int.Input("carry_frames", display_name="Carry Frames", default=0, min=0, max=100000, advanced=True,
                         tooltip="0 uses the engine default. Applies to pin or to warmup with explicit Warm-up Steps."),
            io.Combo.Input("window_rope", display_name="Window RoPE", options=["local", "global"],
                           default="local", advanced=True),
        ])

    @classmethod
    def execute(cls, force_single_pass=False, window_blend="auto", window_frames=0, window_overlap=0,
                warmup_steps=0, carry_frames=0, window_rope="local", options=None):
        if not force_single_pass:
            if window_frames and window_overlap >= window_frames:
                raise ValueError("Window Overlap must be smaller than Window Frames.")
            if window_blend == "pin" and carry_frames:
                window_blend = f"pin:{carry_frames}"
            elif window_blend == "warmup":
                if carry_frames and not warmup_steps:
                    raise ValueError("Set Warm-up Steps to use explicit Carry Frames with warmup.")
                if warmup_steps:
                    window_blend = f"warmup:{warmup_steps}"
                    if carry_frames:
                        window_blend += f":{carry_frames}"
        windows = dict(window_frames=window_frames, window_overlap=window_overlap,
                       window_blend=window_blend, window_rope=window_rope)
        return io.NodeOutput({**(options or {}), "force_single_pass": force_single_pass, "window_settings": windows})


class TelaPreviewSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return settings_schema("MieTelaPreviewSettings", "Tela Preview Settings", [
            io.Boolean.Input("live_preview", display_name="Live Preview", default=False,
                             tooltip="Enable ComfyUI previews while sampling from an empty latent."),
            io.Float.Input("preview_interval", display_name="Refresh Interval (s)",
                           default=PREVIEW_DEFAULTS["interval"], min=0.25, max=10.0, step=0.25),
            io.Int.Input("preview_size", display_name="Long Edge", default=PREVIEW_DEFAULTS["size"], min=64, max=1024, step=8),
            io.Int.Input("preview_frames", display_name="Frames", default=PREVIEW_DEFAULTS["frames"], min=1, max=16),
            io.Int.Input("preview_fps", display_name="Playback FPS", default=PREVIEW_DEFAULTS["fps"], min=1, max=30),
            io.Combo.Input("preview_decoder", display_name="Decoder", options=[PREVIEW_DEFAULTS["decoder"], TAEH3_NAME],
                           default=PREVIEW_DEFAULTS["decoder"]),
        ])

    @classmethod
    def execute(cls, live_preview=False, options=None, **settings):
        return io.NodeOutput({**(options or {}), "live_preview": live_preview, **settings})


class TelaFL2VAReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaFL2VAReferences", display_name="Tela FL2VA References 🐑", category=CATEGORY,
            inputs=[
                io.Image.Input("first_frame", optional=True, display_name="First Frame"),
                io.Image.Input("last_frame", optional=True, display_name="Last Frame"),
                io.Audio.Input("source_audio", optional=True, display_name="Keep Audio"),
            ],
            outputs=[FL2VAReferences.Output("references")],
        )

    @classmethod
    def execute(cls, first_frame=None, last_frame=None, source_audio=None):
        return io.NodeOutput(dict(reference_image=first_frame, last_frame=last_frame, source_audio=source_audio))


class TelaRef2VAReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaRef2VAReferences", display_name="Tela Ref2VA References 🐑", category=CATEGORY,
            inputs=[*ref2va_inputs(accept_image_batches=True), additional_reference_audio_input(),
                    io.Audio.Input("source_audio", optional=True, display_name="Keep Audio"),
                    *ref2va_frame_inputs(suffix=""), persona_pack_input()],
            outputs=[Ref2VAReferences.Output("references")],
        )

    @classmethod
    def execute(cls, lock_first_frame=None, lock_last_frame=None, **references):
        if lock_first_frame is not None or lock_last_frame is not None:
            references["frame_locks"] = (lock_first_frame, lock_last_frame)
        return io.NodeOutput(references)


class TelaSamplerV2(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        from comfy import samplers

        return io.Schema(
            node_id=f"MieTela{cls.mode}SamplerV2", display_name=f"Tela {cls.mode} Sampler V2 🐑", category=CATEGORY,
            inputs=[
                TelaModel.Input("model"),
                io.String.Input("prompt", force_input=True),
                io.Latent.Input("samples", display_name="H3 Latent"),
                cls.reference_type.Input("references", optional=True),
                TelaOptions.Input("options", optional=True, tooltip="Connect runtime, window or preview settings."),
                io.Combo.Input("start_from", display_name="Start From", options=["empty latent", "input latent"]),
                io.Int.Input("seed", default=66, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Int.Input("steps", default=6, min=1, max=100),
                io.Combo.Input("sampler", options=["euler", "lcm", "pika_6", "piflow"]),
                io.Combo.Input("scheduler", options=["default", *samplers.SCHEDULER_NAMES]),
                io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01),
                io.Float.Input("video_shift", display_name="Video Shift", default=12.0, min=1.0, max=24.0, step=0.1,
                               optional=True, advanced=True),
                io.Float.Input("audio_shift", display_name="Audio Shift", default=AUDIO_SHIFT, min=0.1, max=24.0, step=0.1,
                               optional=True, advanced=True),
                io.Sigmas.Input("sigmas", display_name="Sigmas", optional=True, tooltip="Overrides scheduler and step count."),
                io.Sampler.Input("sampler_override", display_name="Sampler Override", optional=True,
                                 tooltip="Connect KSamplerSelect set to Euler, LCM or res_multistep."),
            ],
            outputs=sampler_output_ports(include_images=True),
        )

    @classmethod
    def execute(cls, model, prompt, samples, references=None, options=None, **sampling):
        settings = {**(options or {}), **DEFAULT_SAMPLING, **sampling}
        return sample_h3(model_type=cls.mode, prompt=prompt, samples=samples,
                         strict_runtime_options=True,
                         **model, **(references or {}), **settings)


class TelaFL2VASamplerV2(TelaSamplerV2):
    mode = "FL2VA"
    reference_type = FL2VAReferences


class TelaRef2VASamplerV2(TelaSamplerV2):
    mode = "Ref2VA"
    reference_type = Ref2VAReferences
