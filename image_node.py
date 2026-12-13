"""Tela image node — MiniMax-H3-Image still generation.

Renders a single still with the external Sfumato Tela runtime and returns it as a
native ComfyUI IMAGE tensor, so the result can feed any downstream image node.

The video samplers call `latent_worker.py` (a ctypes binding to Tela) and get a
.npz latent back. Stills are different: Tela's CLI writes a PNG directly when it is
given `--image-vae` and a `.png` output path, so this module drives `tela render`
through the same subprocess helpers the deprecated `TelaRender` node uses.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from comfy import model_management
from comfy_api.latest import io
import folder_paths

from .backend import (
    MAX_REFERENCE_IMAGES,
    allocate_comfy_task_directory, find_executable, prepare_vram_for_subprocess,
    run_output_process, tela_subprocess_env, temporary_inputs,
)
from .lora_modes import lora_arguments
from .nodes import TelaLoRAStack, TelaRuntimeNode, ordered_reference_pictures, save_reference
from .sampler_node import SELECT_ENCODER, SELECT_VAE


MISSING_IMAGE_CHECKPOINT = "(add a MiniMax H3 Image checkpoint)"


def image_checkpoint_names() -> list[str]:
    """Checkpoints that can plausibly drive H3-Image.

    Tela loads whatever `--checkpoint` points at, so every diffusion_models entry is
    offered; the ones whose name mentions image are listed first for convenience.
    """
    names = folder_paths.get_filename_list("diffusion_models") or []
    if not names:
        return [MISSING_IMAGE_CHECKPOINT]
    preferred = [name for name in names if "image" in Path(name).name.lower()]
    rest = [name for name in names if name not in preferred]
    return preferred + rest


def image_command(*, executable, checkpoint, text_encoder, image_vae, prompt_file, output,
                  width, height, steps, seed, sampler, vram_budget, extra_loras=(),
                  reference_images=(), video_vae=None) -> list[str]:
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("Width and height must be positive multiples of 32.")
    command = [
        str(executable), "render",
        "--checkpoint", str(checkpoint),
        "--text-encoder", str(text_encoder),
        "--image-vae", str(image_vae),
        "--prompt", f"@{prompt_file}",
        "--width", str(width), "--height", str(height),
        "--seed", str(seed), "--sampler", sampler,
        "--cfg", "1.0", "--audio", "none",
        "--vram-budget", vram_budget, "--preview", "off", "--lora", "none",
        "-o", str(output),
    ]
    if steps != 0:
        command.extend(["--steps", str(steps)])
    for spec in lora_arguments(checkpoint, extra_loras):
        command.extend(["--lora", spec])
    if reference_images and video_vae is not None:
        command.extend(["--video-vae", str(video_vae)])
    for picture in reference_images:
        command.extend(["--ref", str(picture)])
    return command


def load_still(path: Path) -> torch.Tensor:
    """Read a rendered PNG back as an IMAGE batch of one frame, [1, H, W, 3]."""
    with Image.open(path) as handle:
        rgb = handle.convert("RGB")
        pixels = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).unsqueeze(0)


class TelaImage(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaImage",
            display_name="Tela Image 🐑",
            category="Mie/Tela",
            description=(
                "Generate an image or edit a reference with MiniMax-H3-Image. "
                "Connect the source as Picture 1 and describe what to change and keep. "
                "Needs an H3-Image checkpoint and the 2D Image VAE; returns a ComfyUI IMAGE."
            ),
            not_idempotent=True,
            inputs=[
                io.Combo.Input("checkpoint", options=image_checkpoint_names(),
                               tooltip="MiniMax-H3-Image diffusion model."),
                io.Combo.Input("text_encoder", options=[SELECT_ENCODER, *folder_paths.get_filename_list("text_encoders")],
                               default=SELECT_ENCODER,
                               tooltip="Qwen3-VL 32B text encoder."),
                io.Combo.Input("image_vae", options=[SELECT_VAE, *folder_paths.get_filename_list("vae")],
                               default=SELECT_VAE, display_name="Image VAE (H3)",
                               tooltip="Select a MiniMax H3 2D Image VAE from vae."),
                io.Combo.Input("video_vae", optional=True, display_name="Video VAE",
                               options=["auto", *folder_paths.get_filename_list("vae")], default="auto",
                               tooltip="Editing only. Choose a full H3 Video VAE (INT8 ConvRot or FP16) to encode "
                                       "the references. Auto uses Tela's search paths. Image VAE decodes the result. "
                                       "仅编辑图片时使用。选择完整的 H3 视频 VAE 编码参考图。auto 由 Tela 查找，"
                                       "文生图可留在 auto。图片 VAE 负责解码结果。"),
                io.String.Input("prompt", multiline=True),
                io.Int.Input("width", default=1024, min=32, max=8192, step=32, tooltip="Multiples of 32. 16 MP is 3552x4736."),
                io.Int.Input("height", default=1024, min=32, max=8192, step=32, tooltip="Multiples of 32. 16 MP is 3552x4736."),
                io.Int.Input("steps", default=0, min=0, max=100, display_name="Steps (0 = Auto)",
                             tooltip="0 lets Tela use the checkpoint's native schedule."),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF,
                             control_after_generate=True),
                io.String.Input("sampler", default="euler",
                               tooltip="Any Tela sampler: lcm, euler, piflow, res_2s, euler_ancestral, res_multistep, dpmpp_2m, dpmpp_2m_sde, er_sde, dpmpp_3m_sde."),
                io.String.Input("vram_budget", default="8gb",
                               tooltip="auto, or a hard cap such as 6gb / 8gb / 12gb / 16gb / 7230mb, up to 1024 GiB."),
                io.Autogrow.Input("reference_images", optional=True,
                                  display_name="Reference Pictures",
                                  template=io.Autogrow.TemplatePrefix(
                                      input=io.Image.Input("reference_picture"),
                                      prefix="ref_image_", min=0, max=MAX_REFERENCE_IMAGES,
                                  ),
                                  tooltip="Connect the original image first. Refer to it as <Picture 1> in the edit prompt. "
                                          "Up to nine pictures in connected socket order. No pixel mask is applied."),
                TelaLoRAStack.Input("lora_stack", optional=True),
            ],
            outputs=[io.Image.Output("image")],
        )

    @classmethod
    def execute(cls, checkpoint, text_encoder, image_vae, prompt, width, height,
                steps, seed, sampler, vram_budget, lora_stack=None,
                reference_images=None, video_vae="auto") -> io.NodeOutput:
        if checkpoint == MISSING_IMAGE_CHECKPOINT:
            raise ValueError(MISSING_IMAGE_CHECKPOINT)
        if text_encoder in (SELECT_ENCODER, "auto", ""):
            raise ValueError("Select the H3 text encoder.")
        if image_vae in (SELECT_VAE, "auto"):
            raise ValueError("Select a MiniMax H3 2D Image VAE.")
        if not prompt.strip():
            raise ValueError("Enter an image prompt.")
        executable = find_executable()
        checkpoint_path = Path(folder_paths.get_full_path_or_raise("diffusion_models", checkpoint)).resolve()
        encoder_path = Path(folder_paths.get_full_path_or_raise("text_encoders", text_encoder)).resolve()
        vae_path = Path(folder_paths.get_full_path_or_raise("vae", image_vae)).resolve()
        references = ordered_reference_pictures(reference_images)
        video_path = None
        if references and video_vae not in (None, "", "auto"):
            video_path = Path(folder_paths.get_full_path_or_raise("vae", video_vae)).resolve()

        task = allocate_comfy_task_directory("mie-tela-image-")
        output = task / "tela.png"
        with temporary_inputs("inputs-", parent=task) as work:
            prompt_file = work / "prompt.txt"
            prompt_file.write_text(prompt, encoding="utf-8")
            pictures = [save_reference(image, work / (f"ref-{index}.png"))
                        for index, image in enumerate(references, start=1)]
            command = image_command(
                executable=executable,
                checkpoint=checkpoint_path,
                text_encoder=encoder_path,
                image_vae=vae_path,
                video_vae=video_path,
                prompt_file=prompt_file.relative_to(task),
                output=Path(output.name),
                width=width, height=height, steps=steps, seed=seed,
                sampler=sampler, vram_budget=vram_budget,
                extra_loras=tuple(lora_stack or ()),
                reference_images=[picture.relative_to(task) for picture in pictures],
            )
            prepare_vram_for_subprocess(model_management)
            try:
                run_output_process(
                    command, output,
                    model_management.throw_exception_if_processing_interrupted,
                    "a rendered still",
                    env=tela_subprocess_env(executable), cwd=task,
                )
            except BaseException as error:
                output.unlink(missing_ok=True)
                if references and "video vae encoder not found" in str(error).lower():
                    raise RuntimeError(
                        "Select a full H3 Video VAE (INT8 ConvRot or FP16) to encode reference images. "
                        "Keep the 2D Image VAE for decoding. 编辑图片需要选择完整的视频 VAE 来编码参考图。"
                        f"\n{error}"
                    ) from error
                raise
            image = load_still(output)
        output.unlink(missing_ok=True)
        return io.NodeOutput(image)
