# ComfyUI-Mie-Tela

<img align="right" src="assets/icon.png" alt="ComfyUI-Mie-Tela icon" width="96">

[Tela upstream project](https://github.com/sfumato-ai/tela) · [Tela v0.5.19 release](https://github.com/sfumato-ai/tela/releases/tag/v0.5.19)

**Feature snapshot** · 2026-12-11

[English](README.md) | [简体中文](README_CN.md)

## What this plugin implements

Generate MiniMax H3 images and video with audio in ComfyUI using the official Tela runtime. **Windows and Linux default to Tela v0.5.19 (cu128), with cu134 also available.** GPU workflows were tested with v0.5.19 on Windows and in Linux under WSL2. Both Linux v0.5.19 builds passed package, ABI and CLI checks. [Runtime builds](runtime_release.json)

### Capability matrix

<!-- Update the snapshot date and capability table in both README files when runtime approvals or sampler support change. -->

| Plugin capability | Where it applies | Tela runtime requirement |
| --- | --- | --- |
| **MiniMax H3 Image** | Generate still images from text or add reference images. `Steps = 0` uses the checkpoint's native schedule. | Tested on Windows with v0.5.19 |
| **FL2VA text-to-video and first/last-frame animation, Ref2VA multimodal references** | First pass. Ref2VA accepts reference images, one reference video or image sequence, and one standalone audio track with all approved runtimes. | All approved runtimes |
| **Ref2VA first- and last-frame locks** | First pass and refinement. Lock either end while keeping up to nine ordinary reference pictures. | First-pass locks require v0.5.1 or newer. Combining locks with ordinary references in the first pass requires v0.5.8 or newer. |
| **Two or three standalone audio references** | First-pass Ref2VA. Disconnect Keep Audio to generate sound from multiple reference tracks. | v0.5.8 or newer approved runtime (ABI 5) |
| **Acceleration LoRAs and AV Latent upscaling** | Stack LoRAs with individual strengths. Generate with the six-step Pika preset, or pass the first-stage audio alongside the upscaled video latent into refinement. | All approved runtimes |
| **[Model residency](#model-residency)** | Reuse loaded model weights across video jobs and between the first pass and refinement when their model configurations match and VRAM allows. Tela releases VRAM when ComfyUI needs it. The policy is saved with the workflow. | v0.5.19 (ABI 5) and compatible ComfyUI memory management |
| **Sampler, scheduler, and custom `SIGMAS`** | Select `euler`, `lcm`, `piflow`, or the `pika_6` preset on V2. Connect `KSamplerSelect` for `res_multistep`. With multiple windows, use `pin` for this sampler. | `res_multistep` requires v0.5.8 or newer approved runtime (ABI 5) |
| **VRAM budget and Spark-H3 attention** | First pass and refinement. The default VRAM budget is `auto`. V2 accepts presets and custom values such as `7230mb`. | All approved runtimes |
| **Window settings and Force Single Pass** | First pass. V2 exposes length, overlap, blend, RoPE, warm-up and carry. | Warm-up and custom carry require v0.5.1 or newer approved runtime (ABI 4 or 5) |
| **Live Preview** | First pass. V2 exposes refresh interval, long edge, frame count, playback FPS and preview decoder. | v0.5.1 or newer approved runtime (ABI 4 or 5) |
| **INT8 TileShare** | First-pass native video decoding. | v0.4.8 only (ABI 2) |

V2 keeps options available regardless of the active Tela version. If a selected feature requires a newer runtime, the sampler reports the requirement when it runs. Open **Tela Check Runtime 🐑** and click **Update Tela** to install an approved upgrade. If TileShare is unavailable, turn it off or restore v0.4.8 if it is the installed previous runtime.

[Windows install](#install-on-windows) · [Linux install](#install-on-linux) · [Example workflows](#example-workflows)

## V2 samplers and settings

Set the start mode, seed, steps, sampler, scheduler and denoise on **Tela FL2VA Sampler V2** or **Tela Ref2VA Sampler V2**. Video and audio shifts are advanced controls. Connect custom **SIGMAS** or **KSamplerSelect** directly to the sampler.

[![V2 workflow with chained settings, Ref2VA generation, AV Latent upscaling, FL2VA refinement and video saving](assets/tela-h3-two-stage-v2.png)](assets/tela-h3-two-stage-v2.png)

The example generates with **Pika Ref2VA**, upscales the **AV Latent**, and refines the picture with **TaoMate FL2VA** using `input latent`. **Create Video** combines the refined frames with the first-pass audio. Replace the example reference image with your own. [Open the V2 two-stage workflow](example_workflows/Tela%20H3%20Two%20Stage%20V2.json)

### V1 and V2 at a glance

| | Original samplers (V1) | V2 samplers |
| --- | --- | --- |
| **Models and references** | Choose model files on the sampler and connect reference media directly. | Connect **Tela H3 Models** and, when needed, the matching **Tela FL2VA References** or **Tela Ref2VA References** node. |
| **Runtime settings** | VRAM, attention, Force Single Pass and preview controls are on the sampler. | Connect reusable **Runtime**, **Window** and **Preview** settings through **Options**. **Window Settings** also exposes window length, overlap and blending. |
| **Saved workflows** | Existing V1 workflows continue to use their saved nodes and connections. | Use the V2 example as a starting point for new workflows with reusable settings. |

In **Tela H3 Models**, choose the **Main Model (FL2VA / Ref2VA)** that matches the connected sampler, the **Text Encoder (Qwen3-VL 32B)**, the **Video VAE (H3)** for frames and the **Audio VAE (H3)** for sound. Connect a LoRA stack if needed. The sampler takes a string prompt and an H3 latent.

The screenshot shows **Runtime → Window → Preview → Options** on the first pass. You can connect any combination of these settings. Leave **Options** disconnected to use the defaults.

| Settings node | Controls |
| --- | --- |
| **Tela Runtime Settings** | VRAM budget, custom budget, attention, INT8 TileShare and model residency. |
| **Tela Window Settings** | First-pass window length, overlap, blend, RoPE, warm-up, carry and Force Single Pass. Length and overlap `0` let Tela choose. `warmup` and custom carry require Tela v0.5.1 or newer. Use `pin` with `res_multistep` when generating across multiple windows. |
| **Tela Preview Settings** | Enable the first-pass preview to reveal its refresh interval, size, animation and decoder controls. Defaults to off. |

## Attention in two-stage workflows

The advanced **Attention** control is available on both Tela samplers, for generation and latent refinement. `default` leaves the choice to Tela. With an explicit checkpoint, Tela v0.5.1 uses dense attention by default. `dense` explicitly disables Spark-H3, and `spark` enables it where the runtime can use it. Short sequences can still run with dense attention. [Tela CLI reference](https://github.com/sfumato-ai/tela/blob/v0.5.1/docs/cli.md#L714-L715)

**Two-stage speed test.** Windows V9, RTX 5080, Tela v0.5.1 and an 8 GB Tela budget. The same Ref2VA workflow generated 107 frames at 24 fps, then upscaled the 864 × 480 latent to 1152 × 640. Stage 1 used Pika Ref2VA with `pika_6`. Stage 2 used TaoMate with Euler, 3 steps and 0.2 denoise. Both stages used the attention mode shown. The table averages two seed pairs, with the run order reversed for the second pair.

| Attention | Stage 1 DiT | Stage 2 DiT | Full workflow |
| --- | ---: | ---: | ---: |
| `dense` | 29.3 s | 28.0 s | 118.0 s |
| `spark` | 28.4 s | 23.1 s | 102.3 s |

Spark saved **15.7 seconds on average, about 13% end to end**. Stage 2 showed the larger DiT improvement. Stage 1 timings varied across the two pairs.

## Sampling settings

FL2VA and Ref2VA let you choose the sampler and scheduler independently for generation and latent refinement. Existing workflows keep their saved settings when the new controls are left at their defaults.

| Sampler | Good starting point | Trade-off |
| --- | --- | --- |
| `euler` | Base H3 generation or partial refinement. The TaoMate example uses 3 steps and 0.2 denoise in the second pass. | Most flexible starting point. Base generation generally takes more steps than a matching acceleration adapter. |
| `lcm` | An adapter that calls for LCM. | Use the step count and sigmas recommended for the adapter. |
| `pika_6` | The matching Pika FL2VA or Ref2VA LoRA. | Fixed LCM preset with 6 steps and 1.0 denoise. |
| `piflow` | Supported for pi-H3 adapters. | [Tela pi-H3 example](https://github.com/sfumato-ai/tela/blob/v0.5.1/docs/cli.md#L450-L465) |
| `res_multistep` | A matching adapter such as LightX2V Ref2V 4-step. | Select it through **KSamplerSelect** on a Tela ABI 5 runtime. |

### Custom scheduler and connections

- **Scheduler** is in the sampler’s advanced controls. Start with `default` for a matching acceleration adapter. Choose a ComfyUI scheduler such as `simple`, `karras`, or `exponential` to try another schedule without loading a second model.
- **Sigmas** accepts **Manual Sigmas** or any compatible ComfyUI `SIGMAS` output. The input overrides **Scheduler**, **Steps**, and **Denoise**. Use a strictly decreasing sequence in `[0, 1]` that ends at `0`.
- **Sampler Override** accepts **KSamplerSelect** set to `euler`, `lcm`, or `res_multistep`. Use `res_multistep` with a Tela ABI 5 runtime and a LoRA trained with that sampler. It supports single-pass and `pin` windowing. A long guided render may select `average` automatically. Use a shorter clip, a single pass that fits in VRAM, or a supported sampler such as Euler. Select `piflow` directly in the Tela node for pi-H3. [Tela sampler and windowing reference](https://github.com/sfumato-ai/tela/blob/v0.5.8/docs/cli.md#long-videos--context-windows)
- **Audio Shift** applies to generation and latent refinement. Its default is `3.0`, including when a saved workflow has no Audio Shift input.

### Live preview and VRAM

- **Live Preview** is off by default. Enable it in `empty latent` mode on Tela ABI 4 or 5 to show **Preview Refresh Interval** (default 1 s), **Preview Long Edge** (256 px), **Preview Frames** (1), and **Preview Decoder**. Set **Preview Frames** above 1 to play a silent animated preview and reveal **Preview Playback FPS** (12). Each update previews the current sampling window.
- **Latent2RGB** is the default preview decoder. For a short CPU-decoded preview with the Tiny VAE, place `taeh3.safetensors` in `models/vae_approx` and select it under **Preview Decoder**. The decoder falls back to Latent2RGB when the Tiny VAE is unavailable.
- **VRAM Budget** defaults to `auto` and offers `24gb` and `32gb`. **Custom VRAM Budget** accepts values such as `7230mb` and overrides the menu when filled in. Selected Windows jobs passed at `3gb` or `4gb`. Lower VRAM budgets can increase system RAM use. The `3gb` test on an RTX 3060 Linux instance with 24 GiB of system RAM ran out of system memory. ComfyUI's reference encoding and VAE decoding have their own memory use.

**System requirements.** Windows x64 or Linux x86_64 with a CUDA-capable NVIDIA GPU and compatible driver. [Sfumato Tela project](https://github.com/sfumato-ai/tela)

### Model residency

For Tela v0.5.19 with a compatible ComfyUI memory manager, **Automatic** keeps the video sampler's worker and model available between jobs. Tela can release GPU memory when ComfyUI needs it. **Release After Run** frees the worker at the end of the sample. **Follow Server Default** uses Automatic unless the server sets `MIE_TELA_RESIDENCY=release`.

For V2, set **Model Residency** on **Tela Runtime Settings** and connect its **Options** output to both sampler stages. V1 exposes it under the sampler's advanced controls. The selection is saved with the workflow. Older runtimes and unsupported ComfyUI memory managers use one process per sample.

ComfyUI's **Unload Models and Execution Cache** also releases the plugin's worker, regardless of the open workflow. A running sample finishes and saves its output before the worker exits. Third-party nodes that allocate GPU memory outside ComfyUI may still report an out-of-memory error before Tela can release. You can queue the workflow again after the release.

## Install on Windows

1. In the **Mie V9 launcher** or **ComfyUI Manager**, install from the Git URL [MieMieeeee/ComfyUI-Mie-Tela](https://github.com/MieMieeeee/ComfyUI-Mie-Tela.git). The manager runs the plugin’s install script. Depending on your Manager settings, it may run during the next ComfyUI startup.
2. The installer downloads and verifies the approved official Windows x64 package, currently **v0.5.19 (cu128)**. Installed runtimes are stored by version under `.runtime/`.
3. Start ComfyUI, add **Tela Check Runtime 🐑**, and click **Check Runtime**. The node checks the installed files and launches Tela to verify CUDA on the current ComfyUI server. If the runtime is missing, follow the download and setup instructions. When it reports **Runtime ready**, import an example workflow and select your models and references.

For a manual Git installation, clone the plugin into `ComfyUI/custom_nodes` and run `python install.py` from the plugin folder using ComfyUI’s Python. For a standard Windows portable layout, use the following command from the plugin folder.

```powershell
..\..\..\python_embeded\python.exe install.py
```

### If the automatic download is slow or fails

1. If Python reports a TLS error or the download stalls, end the current attempt and download `tela-windows-x86_64.zip` for a version supported by your installed plugin. The unsuffixed archive is the cu128 build. The Quark Drive mirror is updated with new Windows and Linux packages. [Tela v0.5.19 release](https://github.com/sfumato-ai/tela/releases/tag/v0.5.19) · [Quark Drive offline packages](https://pan.quark.cn/s/bdd6b7526ce2)
2. Place the intact ZIP in the **plugin root**, next to `install.py`. Leave files from the failed attempt alone.
3. Restart ComfyUI. The plugin checks the SHA-256 of the ZIP in the plugin root and extracts it on startup. Use **Tela Check Runtime 🐑** after installation to verify that Tela starts.

## Install on Linux

1. Install the plugin with **ComfyUI Manager** or clone it into `ComfyUI/custom_nodes`. For a manual installation, activate ComfyUI’s Python environment and run `python install.py` from the plugin directory.
2. A fresh installation downloads and verifies **Tela v0.5.19 (cu128)**. For offline installation, place the v0.5.19 `tela-linux-x86_64.tar.gz` archive intact next to `install.py` and restart ComfyUI. Use the same offline steps if your Python environment reports a TLS certificate error. [Tela v0.5.19 official release](https://github.com/sfumato-ai/tela/releases/tag/v0.5.19) · [Quark Drive offline packages](https://pan.quark.cn/s/bdd6b7526ce2)
3. Add **Tela Check Runtime 🐑** and click **Check Runtime** to verify CUDA before running a workflow.

The installer deletes the archive it used after successful extraction and verification. If archive cleanup fails, the installer logs its path and the installed runtime remains usable.

## Update Tela

The upstream runtime changed its license in Tela v0.5.2. See the terms for the version you run. [Tela v0.5.1 license](https://github.com/sfumato-ai/tela/blob/v0.5.1/LICENSE) · [Tela v0.5.8 BSL 1.1 license](https://github.com/sfumato-ai/tela/blob/v0.5.8/LICENSE)

On Windows and Linux, **Update Tela** lets you select a CUDA build and defaults to the active one. New installations start with cu128. To select cu134, the NVIDIA driver must report CUDA 13.0 or later (R580+). The plugin checks the driver before downloading and verifies that the new runtime can initialize CUDA before activating it. For an offline cu134 update, place the matching archive in the plugin root (`tela-windows-x86_64-cu134.zip` or `tela-linux-x86_64-cu134.tar.gz`), select cu134 and click **Install selected build**. [Official Tela archives and driver requirements](https://github.com/sfumato-ai/tela/releases/tag/v0.5.19)

Click **Update Tela** in **Tela Check Runtime 🐑**, or run `python install.py --update` from the plugin directory, to install the newest release approved for your platform in the plugin manifest. New Tela versions become available once the plugin's manifest includes them. Routine ComfyUI Manager updates keep the selected runtime while it remains approved. Switching runtime versions causes workflows to rerun and can change the result for a fixed seed.

Click **Restore Previous Version** if a workflow stops working after an update. The selection persists after restart, and **Update Tela** can activate the newest compatible version again. ComfyUI continues an update if you close the browser. Reopen the page and click **Check Runtime** to see the progress or active version.

If you already have the newest approved archive, place it next to `install.py` and click **Update Tela**. The installer reuses the file when its SHA-256 matches the manifest. Archives outside the manifest stay in place. To manage Tela manually, extract an approved official package and set `TELA_EXECUTABLE` to its executable before starting ComfyUI.

Tela v0.5.19 passed Windows V9 GPU tests for FL2VA, Ref2VA, two-stage sampling, and first-stage live previews. Both Windows CUDA builds can be installed side by side and restored through **Restore Previous Version**.

On Linux x86_64, plugin v0.10.0 passed the AV Latent two-stage test on ComfyUI V9 with an RTX 3080 and Tela v0.5.8 (cu128). Ref2VA generated a 320 × 192 clip, and FL2VA refined the upscaled AV Latent at 480 × 288. Both clips had 22 frames at 24 fps, and their decoded 32 kHz PCM audio matched byte for byte.

Both Tela v0.5.19 Linux archives passed SHA-256 verification, extraction, H3 ABI 5 validation and CLI compatibility checks on Ubuntu under WSL2. Native Linux GPU workflow validation is pending. [Tela v0.5.19 release](https://github.com/sfumato-ai/tela/releases/tag/v0.5.19)

**Check Runtime** reports the active executable, library, ABI, and CUDA status. Saved workflows keep their connections and values. On ABI 4, workflows with `vae_tileshare` enabled use standard INT8 decode.

The legacy **Tela Render 🐑** node needs `ffmpeg` and `ffprobe` on ComfyUI’s PATH.

## Nodes

| Node | Use |
| --- | --- |
| **Tela Check Runtime 🐑** | Click **Check Runtime** to check the installed files, launch Tela, and verify CUDA. |
| **Tela Image 🐑** | Generate a still with MiniMax H3 Image. Select a 2D Image VAE and connect the `IMAGE` output to **Save Image**. |
| **Tela FL2VA Sampler 🐑** | Text-to-video and keyframe generation. Connect an optional `First Frame` or `Last Frame`. |
| **Tela Ref2VA Sampler 🐑** | Multimodal reference-to-video. Connect ordered reference images, a guide video, and reference audio. |
| **Tela Add LoRA 🐑** | Adds one LoRA with its own weight and application mode. Connect the last node's output to either sampler. |

Both samplers support `empty latent` for generation and `input latent` for refinement. Connect the decoded `IMAGE` frames and `AUDIO` to **Create Video** at 24 fps, then connect it to **Save Video**. With VideoHelperSuite, set **Video Combine** to 24 fps and enable `save_output` to save to ComfyUI’s output folder. Use `video_latent` for upscaling or another sampling stage.

Select a model, a **Text Encoder**, a **Video VAE**, and an **Audio VAE**. For `input latent`, select a Video VAE that ComfyUI can load. The default VRAM budget is `auto`.

**INT8 TileShare** is available in `empty latent` mode on Tela v0.4.8 (ABI 2). It defaults to off. Enabling it changes how Tela processes neighboring tiles and may make tile boundaries visible. With an ABI 4 or 5 runtime, V2 reports the unsupported selection at sampling time. The original samplers use the standard INT8 decoder in this case.

**Force Single Pass** defaults to off. Enable it in `empty latent` mode to sample the entire clip in one window at the selected VRAM budget. If the render runs out of VRAM, raise the budget, reduce the resolution or frame count, or turn this option off to allow automatic windowing. The console logs report when Tela switches to windows and whether it used separate prompts.

## Connect references and LoRAs

- **LoRA**. Leave `lora_stack` empty for zero LoRAs. For several LoRAs, connect each **Tela Add LoRA 🐑** output to the next `stack` input and the last output to the sampler (`branch`, `fold`, or `ref` mode). For `pika_6`, connect the matching Pika FL2VA or Ref2VA adapter. This preset fixes the step count at 6 and denoise at 1.0.
- **Images**. FL2VA uses **First Frame** and **Last Frame** for the opening and closing frames. In Ref2VA, connect **Add Reference Picture** to reveal the next socket, up to **nine** images. Connected images are numbered from `<Picture 1>` onward.
- **Video and audio**. **Reference Video (Ref2VA)** takes one guide, referenced as `<Video 1>`. The sampler reads the frame rate from a `VIDEO` input and converts the guide to 24 fps. For VideoHelperSuite `IMAGE` batches, set **force_rate** to 24 when loading footage at another frame rate. **Reference Audio (Ref2VA)** requires a picture or guide video. With a Tela ABI 5 runtime in `empty latent` mode, connect the first clip to reveal sockets for up to three standalone references. With images alone, they map to `<Audio 1>` through `<Audio 3>` in socket order. One external clip replaces the guide video's soundtrack. With multiple external clips, a retained guide soundtrack can take the first audio number.
- **Ref2VA frame locks**. Connect **First Frame (Ref2VA)** or **Last Frame (Ref2VA)** on the original sampler, or **First Frame** and **Last Frame** on **Tela Ref2VA References** for V2. In `empty latent` mode, Tela pins the supplied endpoints after the ordinary reference pictures. The nine-picture limit applies to ordinary references, and their `<Picture 1>` onward numbering stays the same. You can also connect a guide video or select an existing **Persona Pack** by name or path. First-pass frame locks require Tela v0.5.1 or newer. Use v0.5.8 or newer to combine them with ordinary reference pictures in the first pass. In `input latent` mode, ComfyUI adds the endpoints as H3 guides alongside the ordinary references. **Persona Pack** applies only to first-pass generation with frame locks.
- **Keep Audio**. In `empty latent` mode, both FL2VA and Ref2VA use this socket for a fixed soundtrack. Disconnect it to generate audio from multiple standalone references. In `input latent` mode, both samplers ignore this socket.

The plugin accepts one guide video. Tela v0.4.8 and v0.5.1 support one standalone reference clip through the plugin.

## Model files

The nodes use ComfyUI’s model folders and any extra folders defined in `extra_model_paths.yaml`.

Both samplers let you select registered weights under **Text Encoder**, **Video VAE**, and **Audio VAE** using the recommended filenames below. In `input latent` mode, ComfyUI encodes references and decodes output frames. The two-stage example uses the same INT8 ConvRot Video VAE for both passes. If ComfyUI fails to load it during refinement, select `minimax_h3_video_vae_fp16.safetensors` in the second sampler. A separate **VAE Decode** node uses the VAE connected to it.

| ComfyUI folder | File |
| --- | --- |
| `diffusion_models` | A Tela-compatible H3 FL2VA or Ref2VA video checkpoint. The examples use Pruned INT8. |
| `text_encoders` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
| `vae` | `minimax_h3_video_vae_int8_convrot.safetensors` and `minimax_h3_audio_vae_fp32.safetensors`. |
| `loras` | A compatible H3 LoRA for your sampler preset. The two-stage workflow uses Pika Ref2VA and TaoMate 3-step. |
| `latent_upscale_models` | `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors` for the two-stage workflow. |

## Example workflows

**Images.** Choose the H3 Image diffusion model, the Qwen3-VL text encoder and the H3 2D Image VAE. The example uses `minimax_h3_image_pruned_int8_convrot.safetensors`, `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` and `minimax_h3_image_vae_fp16.safetensors`. It renders at 2048 × 2048 with an `8gb` VRAM budget and Auto steps. [Tela H3 Image workflow](example_workflows/Tela%20H3%20Image.json)

| Workflow | V1 | V2 |
| --- | --- | --- |
| **FL2VA generation.** Generate and save a clip from text. Connect a first or last frame if needed. | [V1 workflow](example_workflows/Tela%20FL2VA%20Sampler%20%F0%9F%90%91.json) | [V2 workflow](example_workflows/Tela%20FL2VA%20Sampler%20V2%20%F0%9F%90%91.json) |
| **FL2VA live preview and VRAM budget.** Try the `7230mb` custom budget. Set **Preview Frames** above 1 for an animated preview. | [V1 workflow](example_workflows/Tela%20FL2VA%20Preview%20and%20VRAM%20Budget.json) | [V2 workflow](example_workflows/Tela%20FL2VA%20Preview%20and%20VRAM%20Budget%20V2.json) |
| **Ref2VA multimodal references.** Stack two LoRAs and connect two images, a guide video and a soundtrack through **Keep Audio**. | [V1 workflow](example_workflows/Tela%20Ref2VA%20Sampler%20%F0%9F%90%91.json) | [V2 workflow](example_workflows/Tela%20Ref2VA%20Sampler%20V2%20%F0%9F%90%91.json) |
| **Ref2VA with three audio references.** Use `res_multistep`, custom SIGMAS and the matching Ref2V four-step LoRA. | [V1 workflow](example_workflows/Tela%20Ref2VA%20Three%20Audio%20References%20and%20Sampler%20Override.json) | [V2 workflow](example_workflows/Tela%20Ref2VA%20Three%20Audio%20References%20and%20Sampler%20Override%20V2.json) |
| **H3 two-stage upscaling.** Run Pika Ref2VA, upscale the AV Latent with the H3 3D upscaler and refine with TaoMate FL2VA. The final video keeps the first-pass audio. | [V1 workflow](example_workflows/Tela%20H3%20Two%20Stage.json) | [V2 workflow](example_workflows/Tela%20H3%20Two%20Stage%20V2.json) |
| **Ref2VA first and last frames with two-stage upscaling.** Use two picture references in both passes and lock the first and last frames in Stage 1. Upscale the AV Latent from 480 × 864 to 640 × 1152 before refinement, keeping the first-pass audio. Requires Tela v0.5.8 or newer. | [V1 workflow](example_workflows/Tela%20Ref2VA%20First%20and%20Last%20Frames%20Two%20Stage.json) | [V2 workflow](example_workflows/Tela%20Ref2VA%20First%20and%20Last%20Frames%20Two%20Stage%20V2.json) |

After importing, select the model files and reference media available on your machine. For a new video size, use dimensions divisible by 32 and a frame count of `17 × n + 5`.

### Two-stage wiring

1. **Stage 1.** Connect **Empty MiniMax H3 AV Latent** to **Tela Ref2VA Sampler 🐑** and select `empty latent`. The example uses `pika_6`, denoise 1.0, and an external Pika LoRA.
2. **Stage 2.** Connect the first sampler's **AV Latent** through **MiniMax H3 Latent Upscale With Model** to **Tela FL2VA Sampler 🐑** with `input latent`. The upscaler carries the audio latent through, and Stage 2 keeps it fixed while refining the picture. The example uses Euler with 3 steps, denoise 0.2, and an external TaoMate LoRA. In **Create Video**, connect the Stage 2 images and the first sampler's original **AUDIO** output.

The first-and-last-frame example uses **Ref2VA** for both passes. Replace the two endpoint images and the two reference pictures. Leave the first and last frame inputs disconnected in Stage 2 for a smoother transition between the endpoints and adjacent frames. In V2, use a separate **Tela Ref2VA References** node for each pass.

## Development checks

Run `python -m unittest discover -s tests -v` from the plugin root.
