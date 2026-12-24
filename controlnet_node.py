"""Tela ControlNet Settings: structure control for the V2 samplers through Tela's --controlnet and --control."""
from fractions import Fraction
import logging
import os
from pathlib import Path
import shutil

import folder_paths
import torch
from comfy_api.latest import Types, io

from .backend import H3_FPS, allocate_comfy_task_directory
from .cli_media import _components_to_file, upright_video_source
from .nodes import save_reference
from .sampler_v2 import settings_schema

logger = logging.getLogger(__name__)

# ComfyUI registers this folder by default, and Tela keeps its ControlNets there too.
MODEL_FOLDER = "model_patches"
NO_CONTROLNET = "Add an H3 ControlNet to models/model_patches"
CONTROL_CLIP = "control.mkv"
CONTROL_IMAGE = "control.png"


def controlnet_models():
    return folder_paths.get_filename_list(MODEL_FOLDER) or [NO_CONTROLNET]


def write_control(control, work):
    """The control media as a file Tela reads: the VIDEO's own file, a PNG for one IMAGE, a 24 fps clip for a batch."""
    if not isinstance(control, torch.Tensor):
        source = upright_video_source(control, work)
        if os.name != "nt" or str(source).isascii():
            return source
        # Before v0.5.26, Tela cannot open a name like 舞蹈.mp4 in the samplers. See worker_file().
        target = work / f"control{source.suffix}"
        shutil.copyfile(source, target)
        return target
    if control.ndim != 4 or not len(control) or control.shape[-1] not in (1, 3, 4):
        raise ValueError("The control IMAGE needs frames of shape [N, H, W, C].")
    if len(control) == 1:
        return save_reference(control, work / CONTROL_IMAGE)
    frames = control.expand(-1, -1, -1, 3) if control.shape[-1] == 1 else control[..., :3]
    target = work / CONTROL_CLIP
    _components_to_file(Types.VideoComponents(images=frames, frame_rate=Fraction(H3_FPS), audio=None), target)
    return target


class TelaControlNetSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return settings_schema("MieTelaControlNetSettings", "Tela ControlNet Settings", description=(
            "Choose an H3 ControlNet and the depth, pose or Canny clip or image it follows. "
            "Connect options to a V2 sampler that starts from an empty latent."
        ), inputs=[
            io.MultiType.Input("control", types=[io.Video, io.Image], display_name="Control",
                               tooltip="Depth, pose or Canny guide: a VIDEO, one IMAGE, or an IMAGE batch at 24 fps. Tela "
                                       "centre-crops it to the render size; a shorter clip holds its last frame. "
                                       "深度、姿态或边缘控制视频或图片，IMAGE 批次按 24 fps 计。"),
            io.Combo.Input("model", display_name="ControlNet", options=controlnet_models(),
                           tooltip="An H3 ControlNet in models/model_patches, such as the Fun ControlNet-Union v2 INT8 "
                                   "pruned file. Needs a pruned INT8 or BF16 H3 video checkpoint."),
            io.Float.Input("strength", display_name="Strength", default=1.0, min=0.0, max=10.0, step=0.05),
            io.Float.Input("start", display_name="Start", default=0.0, min=0.0, max=1.0, step=0.01,
                           tooltip="Share of the schedule where control begins; 0 is the first step."),
            io.Float.Input("end", display_name="End", default=1.0, min=0.0, max=1.0, step=0.01,
                           tooltip="Share of the schedule where control ends; 1 is the last step."),
        ])

    @classmethod
    def execute(cls, control, model, strength=1.0, start=0.0, end=1.0, options=None):
        if not model or model == NO_CONTROLNET:
            raise ValueError(NO_CONTROLNET)
        path = Path(folder_paths.get_full_path_or_raise(MODEL_FOLDER, model)).resolve()
        work = allocate_comfy_task_directory("mie-tela-control-")
        source = write_control(control, work)
        logger.info("[Mie-Tela] ControlNet %s strength=%g schedule=%g-%g control=%s", path.name, strength, start, end,
                    source.name)
        return io.NodeOutput({**(options or {}), "controlnet": {
            "model": str(path), "strength": float(strength), "start": float(start), "end": float(end),
            "control": str(source)}})
