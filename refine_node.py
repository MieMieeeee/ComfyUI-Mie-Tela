"""Run a separate Tela refinement pass from an upscaled H3 latent."""

from pathlib import Path
import json
import logging
import sys
from time import sleep

import folder_paths
from comfy import model_management
from comfy_api.latest import io
from safetensors.torch import load_file, save_file

from .backend import (
    LoRA, allocate_comfy_task_directory, find_executable, find_h3_library, manual_runtime_identity, prepare_vram_for_subprocess, run_output_process,
    tela_subprocess_env,
)
from .latent_worker import NATIVE_REPLAY_RUNTIME, UPGRADE_TELA_HINT
from .nodes import MISSING_CHECKPOINT, TelaRuntimeNode, checkpoint_names, lora_names
from .refine_request import AUDIO_SHIFT, VIDEO_SHIFT, build_request, simple_refine_sigmas, split_latents
from .residency import FOLLOW_SERVER, try_resident_task


logger = logging.getLogger(__name__)


class TelaRefineLatent(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaRefineLatent",
            display_name="Tela Refine Latent 🐑",
            category="Mie/Tela",
            is_deprecated=True,
            description="Run Tela Euler refinement from an upscaled H3 latent with MiniMax H3 positive conditioning. An attached audio latent is held fixed.",
            inputs=[
                io.Latent.Input("samples", display_name="Starting Latent"),
                io.Conditioning.Input("positive"),
                io.Combo.Input("checkpoint", options=checkpoint_names()),
                io.Combo.Input("lora", options=lora_names()),
                io.Float.Input("lora_strength", default=0.75, min=-4.0, max=4.0, step=0.01),
                io.Int.Input("steps", default=3, min=1, max=100),
                io.Float.Input("denoise", default=0.2, min=0.0, max=1.0, step=0.01),
                io.Int.Input("seed", default=66, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Combo.Input("vram_budget", options=["auto", "6gb", "8gb", "12gb", "16gb"]),
            ],
            outputs=[io.Latent.Output("video_latent")],
        )

    @classmethod
    def execute(cls, samples, positive, checkpoint, lora, lora_strength, steps, denoise, seed, vram_budget):
        video, audio = split_latents(samples)
        if denoise == 0:
            return io.NodeOutput({"samples": video})
        if checkpoint == MISSING_CHECKPOINT:
            raise ValueError("Select a MiniMax H3 checkpoint for Tela refinement.")
        loras = ()
        if lora != "none" and lora_strength:
            lora_path = Path(folder_paths.get_full_path_or_raise("loras", lora)).resolve()
            loras = (LoRA(lora_path, lora_strength),)
        sigmas = simple_refine_sigmas(steps, denoise)
        return io.NodeOutput(refine_latent(video, audio, positive, checkpoint, loras, "euler", sigmas, seed, vram_budget))


def refine_latent(video, audio, positive, checkpoint, loras, sampler, sigmas, seed, vram_budget,
                  video_shift=VIDEO_SHIFT, *, spark=None, audio_shift=AUDIO_SHIFT, residency_policy=FOLLOW_SERVER):
    executable = find_executable()
    try:
        library = find_h3_library(executable)
    except FileNotFoundError:
        library = None
    native_replay = False
    if library is not None or sampler == "res_multistep":
        stat = executable.stat()
        version, abi = manual_runtime_identity(executable, stat.st_mtime_ns, stat.st_size)
        if sampler == "res_multistep" and abi < 5:
            raise ValueError(f"res_multistep requires Tela v0.5.8 (H3 ABI 5). {UPGRADE_TELA_HINT}")
        native_replay = library is not None and (version, abi) == NATIVE_REPLAY_RUNTIME
    checkpoint_path = Path(folder_paths.get_full_path_or_raise("diffusion_models", checkpoint)).resolve()
    work = allocate_comfy_task_directory("mie-tela-refine-")
    request_path = work / "request.safetensors"
    output = work / "refined.safetensors"
    config = work / "replay.json"
    command = [
        str(executable), "render", "--request", request_path.name, "-o", output.name,
        "--checkpoint", str(checkpoint_path), "--audio", "none", "--preview", "off",
        "--vram-budget", vram_budget, "--lora", "none",
    ]
    if spark is not None:
        command.extend(("--spark", spark))
    for lora in loras:
        command.extend(("--lora", lora.argument()))

    try:
        save_file(build_request(video, audio, positive, sigmas, seed, sampler, video_shift, audio_shift=audio_shift), request_path)
        if native_replay:
            cli_options = command[6:]
            options = [f"{key[2:]}={value}" for key, value in zip(cli_options[::2], cli_options[1::2])]
            config.write_text(json.dumps({
                "library": str(library), "request": request_path.name,
                "latent_shape": list(video.shape[1:]), "options": options,
            }), encoding="utf-8")
            worker = Path(__file__).with_name("latent_worker.py")
            command = [sys.executable, str(worker), str(config), str(output)]
        description = "a refined H3 latent"
        if not native_replay or not try_resident_task(executable, library, config, output, model_management,
                                                       description, residency_policy=residency_policy):
            prepare_vram_for_subprocess(model_management)
            run_output_process(command, output, model_management.throw_exception_if_processing_interrupted,
                               description, env=tela_subprocess_env(executable), cwd=work)
        refined = load_file(output)["video"].unsqueeze(0)
        if refined.shape != video.shape:
            shape = tuple(refined.shape)
            del refined
            raise RuntimeError(f"Tela returned latent shape {shape}, expected {tuple(video.shape)}.")
        if sys.platform == "win32":
            # Release any file-backed storage before Windows tries to remove the result file.
            refined = refined.clone()
        return {"samples": refined}
    finally:
        # Keep refined.log and retry briefly if another Windows handle still holds a tensor file.
        for path in (request_path, output, config):
            for delay in (0.05, 0.1, 0.2, None):
                try:
                    path.unlink(missing_ok=True)
                    break
                except OSError as error:
                    if delay is None or getattr(error, "winerror", None) not in (5, 32, 33):
                        logger.warning("Could not remove Tela refinement file %s: %s", path, error)
                        break
                    sleep(delay)
