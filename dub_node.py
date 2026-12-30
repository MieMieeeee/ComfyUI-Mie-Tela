"""A generated soundtrack for an existing clip, through Tela's --dub. The picture is copied, not rendered again."""
from fractions import Fraction

from comfy import model_management
from comfy_api.latest import InputImpl, Types, io

from .backend import (allocate_comfy_task_directory, executable_features, find_executable, run_output_process,
                      tela_subprocess_env, temporary_inputs)
from .cli_media import cli_handoff, run_cli, runtime_args, upright_clip, weight_path, write_prompt
from .h3_canvas import original_file
from .latent_worker import UPGRADE_TELA_HINT
from .lora_modes import lora_arguments
from .nodes import TelaRuntimeNode, save_audio_reference, seed_input
from .sampler_node import effective_vram_budget
from .sampler_v2 import MORE_SAMPLERS, TelaModel, TelaOptions

DEFAULT_SAMPLER = "default"
# The result keeps the container of the clip. Matroska can hold the picture of every other format.
CONTAINERS = {".mp4": ".mp4", ".m4v": ".mp4", ".mov": ".mov", ".webm": ".webm"}


def dub_source(video, work):
    """The clip as a file. Its picture ends up in the result, so an edited clip is encoded the way Save Video does it."""
    source = original_file(video)
    if source is None:
        source = work / "source.mp4"
        video.save_to(str(source), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.AUTO)
    return source


def join_original_picture(source, dubbed, output):
    """Tela's sound next to the picture of the clip itself, which keeps its rotation tag. Both are copied."""
    import av

    with av.open(str(source)) as clip:
        picture = clip.streams.video[0]
        # Tela's sound starts with the first picture. A clip that was cut without encoding may show it later.
        delay = (picture.start_time or 0) * picture.time_base - Fraction(clip.start_time or 0, av.time_base)
    with av.open(str(dubbed)) as clip:
        comment = clip.metadata.get("comment", "")
    env = tela_subprocess_env(find_executable())
    command = [env.get("TELA_FFMPEG", "ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", str(source),
               "-itsoffset", f"{float(delay):.6f}", "-i", str(dubbed), "-map", "0:v:0", "-map", "1:a:0",
               "-c", "copy", "-metadata", f"comment={comment}", str(output)]
    try:
        run_output_process(command, output, model_management.throw_exception_if_processing_interrupted,
                           output.name, env=env)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return output


def read_sound(path):
    """The soundtrack as AUDIO. Some decoders also return the padding after its end."""
    import av
    from comfy_extras.nodes_audio import load

    waveform, rate = load(str(path))
    with av.open(str(path)) as clip:
        track = clip.streams.audio[0]
        end = round(track.duration * track.time_base * rate) if track.duration else None
    return {"waveform": waveform[None, :, :end].contiguous(), "sample_rate": rate}


class TelaDubVideo(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaDubVideo", display_name="Tela Dub Video 🐑", category="Mie/Tela",
            description="Generate a soundtrack that follows the picture of an existing clip. "
                        "The picture is copied into the result, and its old sound is replaced.",
            inputs=[
                TelaModel.Input("model"),
                io.Video.Input("video"),
                io.String.Input("prompt", multiline=True,
                                tooltip="Describe the sound: ambience, effects, music or speech. "
                                        "描述需要的声音：环境声、音效、音乐或人声。"),
                seed_input(),
                io.Int.Input("steps", default=0, min=0, max=1000, display_name="Steps (0 = Default)",
                             tooltip="0 uses Tela's six Pika steps. Set 8 for an 8-step LoRA. "
                                     "填 0 时使用 Tela 的六步 Pika 时间表，8 步 LoRA 填 8。"),
                io.Combo.Input("sampler", options=[DEFAULT_SAMPLER, "euler", "lcm", "piflow", *MORE_SAMPLERS],
                               tooltip="default is Tela's own choice, lcm. "
                                       "Use euler for 20 or more steps without a few-step LoRA. "
                                       "default 为 Tela 自带的 lcm。不用少步 LoRA、跑 20 步以上时选 euler。"),
                io.Float.Input("megapixels", default=0.5, min=0.0, max=16.0, step=0.01,
                               display_name="Megapixels (0 = Source Size)",
                               tooltip="Pixel area at which the model watches the clip. "
                                       "The picture in the result stays the same. "
                                       "模型观看视频时使用的像素面积，不影响输出画面。"),
                io.Int.Input("frames", default=0, min=0, max=1000000, display_name="Frames (0 = Default)",
                             advanced=True,
                             tooltip="0 dubs the whole clip at 24 fps, shortened to 17 × n + 5 frames. "
                                     "The rest stays silent. "
                                     "填 0 时为整段视频配音，按 24 fps 计，并缩短到 17 × n + 5 帧，其余部分无声。"),
                io.Audio.Input("reference_audio", optional=True, display_name="Reference Audio (Ref2VA)",
                               tooltip="One voice or sound to follow, for Ref2VA models. Call it <Audio 1> in the prompt. "
                                       "一段参考人声或声音，用于 Ref2VA 主模型，在提示词中写作 <Audio 1>。"),
                TelaOptions.Input("options", optional=True,
                                  tooltip="Chain Tela Runtime Settings or Tela Guidance Settings. "
                                          "可接 Tela Runtime Settings 或 Tela Guidance Settings。"),
            ],
            outputs=[io.Video.Output("video"), io.Audio.Output("audio")],
        )

    @classmethod
    def execute(cls, model, video, prompt, seed, steps=0, sampler=DEFAULT_SAMPLER, megapixels=0.5, frames=0,
                reference_audio=None, options=None):
        settings = options or {}
        if "dub" not in executable_features(find_executable()):
            raise ValueError(f"Tela Dub Video requires Tela v0.5.22 or newer. {UPGRADE_TELA_HINT}")
        checkpoint = weight_path("diffusion_models", model["checkpoint"])
        vae = weight_path("vae", model["video_vae"])
        budget = effective_vram_budget(settings.get("vram_budget", "auto"), settings.get("custom_vram_budget", ""))
        task = allocate_comfy_task_directory("mie-tela-dub-")
        with temporary_inputs("inputs-", parent=task) as work:
            source = dub_source(video, work)
            clip = upright_clip(source, work)
            args = ["--checkpoint", str(checkpoint),
                    "--text-encoder", str(weight_path("text_encoders", model["text_encoder"])),
                    "--video-vae", str(vae), "--video-vae-decode", str(vae),
                    "--audio-vae", str(weight_path("vae", model["audio_vae"])),
                    "--dub", str(clip), "--prompt", write_prompt(work, prompt),
                    "--seed", str(seed), "--vram-budget", budget]
            if model.get("plato_key"):
                args.extend(["--plato-key", str(weight_path("plato_keys", model["plato_key"]))])
            # Without "none", Tela adds its default preset (a LoRA and Spark) to the checkpoint named in it.
            for item in ("none", *lora_arguments(checkpoint, model.get("lora_stack") or ())):
                args.extend(["--lora", item])
            if steps:
                args.extend(["--steps", str(steps)])
            if sampler != DEFAULT_SAMPLER:
                args.extend(["--sampler", sampler])
            if megapixels:
                args.extend(["--size", f"{megapixels:g}mp"])
            if frames:
                args.extend(["--frames", str(frames)])
            if reference_audio is not None:
                args.extend(["--ref", str(save_audio_reference(reference_audio, work / "reference.wav"))])
            args.extend(runtime_args(settings, h3=True, work=work, frames=frames))
            suffix = CONTAINERS.get(source.suffix.lower(), ".mkv")
            run = cli_handoff(settings, budget)
            if clip is source:
                output = run_cli(task, args, "dub" + suffix, **run)
            else:  # Tela copies the picture of the file it reads, here the upright copy. WebM cannot hold its AAC sound.
                dubbed = run_cli(task, args, "upright.mov", **run)
                try:
                    output = join_original_picture(source, dubbed, task / ("dub" + suffix.replace(".webm", ".mkv")))
                finally:
                    dubbed.unlink()
        return io.NodeOutput(InputImpl.VideoFromFile(str(output)), read_sound(output))
