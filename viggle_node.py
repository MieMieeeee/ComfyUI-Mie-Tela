"""Viggle Remake uses a source video followed by picture references."""

from comfy_api.latest import io

from .backend import allocate_comfy_task_directory, temporary_inputs
from .cli_media import (
    pictures_input, run_cli, runtime_args, video_output, video_source, weight_input, weight_path, write_pictures, write_prompt,
)
from .nodes import TelaRuntimeNode

EDIT_KNOTS = "1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0"


def viggle_args(checkpoint, text_encoder, video_vae, audio_vae, task_type, source, pictures,
                prompt, size, frames, seed, pins, knots, vram_budget):
    args = ["--preset", "viggle-remake", "--checkpoint", str(checkpoint),
            "--text-encoder", str(text_encoder), "--video-vae", str(video_vae),
            "--video-vae-decode", str(video_vae), "--audio-vae", str(audio_vae),
            "--ref", str(source)]
    for picture in pictures:
        args.extend(["--ref", str(picture)])
    args.extend(["--prompt", prompt, "--seed", str(seed)])
    if frames:
        args.extend(["--frames", str(frames)])
    for key, value in (("--size", size), ("--pins", pins), ("--vram-budget", vram_budget)):
        if value.strip():
            args.extend([key, value.strip()])
    schedule = knots.strip() or (EDIT_KNOTS if task_type == "edit" else "")
    if schedule:
        args.extend(["--knots", schedule])
    return args


class TelaViggleRemake(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaViggleRemake", display_name="Tela Viggle Remake 🐑", category="Mie/Tela",
            is_deprecated=True,
            description="Video editing or subject replacement with dedicated Viggle Remake weights.",
            inputs=[
                io.Video.Input("video"),
                weight_input("checkpoint", "diffusion_models", "Viggle Model"),
                weight_input("text_encoder", "text_encoders", "Text Encoder"),
                weight_input("video_vae", "vae", "Video VAE"),
                weight_input("audio_vae", "vae", "Audio VAE"),
                io.Combo.Input("task_type", options=["swap", "edit"],
                               tooltip="Select matching weights above. Edit uses the official six-step knots. "
                                       "请同时选择对应的主模型，Edit 使用官方六步时间表。"),
                io.String.Input("prompt", multiline=True),
                io.String.Input("size", default="", tooltip="e.g. 960x544 or 0.57mp. Blank = Tela default."),
                io.Int.Input("frames", default=0, min=0, max=1000000, display_name="Frames (0 = Default)"),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.String.Input("pins", default="", tooltip="Picture order only, e.g. none,0. 按参考图片顺序指定帧号。"),
                io.String.Input("knots", default="", tooltip="Override the task schedule with comma-separated sigmas.",
                                advanced=True),
                io.String.Input("vram_budget", default="auto"),
                pictures_input(),
            ], outputs=[io.Video.Output("video")],
        )

    @classmethod
    def execute(cls, video, checkpoint, text_encoder, video_vae, audio_vae, task_type, prompt,
                size, frames, seed, pins, knots, vram_budget, reference_images=None, runtime_options=None):
        task = allocate_comfy_task_directory("mie-tela-remake-")
        with temporary_inputs("inputs-", parent=task) as work:
            args = viggle_args(
                weight_path("diffusion_models", checkpoint), weight_path("text_encoders", text_encoder),
                weight_path("vae", video_vae), weight_path("vae", audio_vae), task_type,
                video_source(video, work), write_pictures(reference_images, work),
                write_prompt(work, prompt), size, frames, seed, pins, knots, vram_budget,
            )
            args.extend(runtime_args(runtime_options, h3=True, work=work, frames=frames))
            output = run_cli(task, args, "remake.mp4")
        return video_output(output)
