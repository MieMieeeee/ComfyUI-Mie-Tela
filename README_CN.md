# ComfyUI-Mie-Tela

<img align="right" src="assets/icon.png" alt="ComfyUI-Mie-Tela 图标" width="96">

[Tela 官方项目](https://github.com/sfumato-ai/tela) · [Tela v0.5.19 发布页](https://github.com/sfumato-ai/tela/releases/tag/v0.5.19)

**功能快照** · 2026-12-11

[English](README.md) | [简体中文](README_CN.md)

## 插件实现了什么

把 Tela 官方运行时接入 ComfyUI，用 MiniMax H3 Image 生成图片，用 MiniMax H3 生成有声视频。**Windows 和 Linux 均默认安装 Tela v0.5.19（cu128），也可选 cu134。** Windows 和 WSL2 下的 Linux 已用 v0.5.19 完成 GPU 工作流实测。v0.5.19 的两个 Linux 构建已通过安装包、ABI 和 CLI 检查。 [运行时清单](runtime_release.json)

### 功能与版本支持

<!-- 更新运行时验收范围或采样功能时，同步更新两份 README 的快照日期和能力表。 -->

| 插件功能 | 适用流程 | Tela 运行时要求 |
| --- | --- | --- |
| **MiniMax H3 Image 图片生成** | 支持文生图和参考图输入。`Steps = 0` 时使用模型内置的采样调度。 | 已用 v0.5.19 在 Windows 实测 |
| **FL2VA 文生视频和首尾帧生视频，Ref2VA 全能参考** | 一采。Ref2VA 可接参考图、一路参考视频或图片序列，以及一路独立参考音频。 | 所有已验收版本 |
| **Ref2VA 首尾帧锁定** | 一采和二采均可锁定任一端，并保留最多 9 张普通参考图。 | 一采单独锁帧需要 v0.5.1 或更新版本。与普通参考图混用需要 v0.5.8 或更新版本。 |
| **两至三路独立参考音频** | Ref2VA 一采。断开 Keep Audio 后，Tela 可以根据多段参考生成音轨。 | v0.5.8 或更新的已验收版本（ABI 5） |
| **加速 LoRA 与 AV Latent 二阶段放大** | 支持 Pika 六步和多 LoRA 独立调权重。放大一采视频 latent，同时把一采音频带入二采。 | 所有已验收版本 |
| **[模型常驻](#模型驻留)** | 模型配置相同且显存充足时，连续出片或从一采切到二采都能复用已加载的权重。ComfyUI 需要显存时，Tela 会让出空间。驻留策略随工作流保存。 | v0.5.19（ABI 5）及兼容的 ComfyUI 显存管理 |
| **采样器、调度器与自定义 `SIGMAS`** | V2 可直接选 `euler`、`lcm`、`piflow` 或 `pika_6` 预设。`res_multistep` 通过 `KSamplerSelect` 接入，多窗运行时选 `pin`。 | `res_multistep` 需要 v0.5.8 或更新的已验收版本（ABI 5） |
| **显存预算与 Spark-H3 注意力优化** | 用于一采和二采。显存预算默认 `auto`，V2 可选档位，也可输入 `7230mb` 等自定义值。 | 所有已验收版本 |
| **分窗设置与强制单窗** | 用于一采。V2 可设窗口长度、重叠、混合模式、RoPE、Warm-up 和 Carry。 | Warm-up 和自定义 Carry 需要 v0.5.1 或更新的已验收版本（ABI 4 或 5） |
| **实时预览** | 用于一采。V2 可设刷新间隔、长边、帧数、播放帧率和预览解码器。 | v0.5.1 或更新的已验收版本（ABI 4 或 5） |
| **INT8 TileShare** | 用于一采的 Tela 原生视频解码。 | 仅 v0.4.8（ABI 2） |

V2 的选项始终可见。所选功能需要更新的运行时，执行采样时会提示所需版本。打开 **Tela Check Runtime 🐑**，点击 **Update Tela** 即可安装已验收的升级版本。当前运行时不支持 TileShare 时，可以关闭它。如果上一版是已安装的 v0.4.8，也可以通过运行时检查节点回退。

[Windows 安装](#windows-安装) · [Linux 安装](#linux-安装) · [示例工作流](#示例工作流)

## V2 采样节点和设置

**Tela FL2VA Sampler V2** 和 **Tela Ref2VA Sampler V2** 把采样起点、种子、步数、采样器、调度器和降噪留在采样节点上。音视频 Shift 在高级设置里，自定义 **SIGMAS** 和 **KSamplerSelect** 可以直接接入。

[![V2 两阶段工作流，包含一采设置链、Ref2VA 一采、AV Latent 放大、FL2VA 二采和视频保存](assets/tela-h3-two-stage-v2.png)](assets/tela-h3-two-stage-v2.png)

图中先用 **Pika Ref2VA** 一采，再放大 **AV Latent**，最后用 **TaoMate FL2VA** 从 `input latent` 开始二采。**Create Video** 将二采画面和一采音轨合成视频。导入后可替换成自己的参考图。 [打开 V2 两阶段示例](example_workflows/Tela%20H3%20Two%20Stage%20V2.json)

### V1 与 V2 的区别

| | 原版采样节点（V1） | V2 采样节点 |
| --- | --- | --- |
| **模型与参考素材** | 在采样节点选择模型文件，参考素材直接接入。 | 接入 **Tela H3 Models**，按需再接 **Tela FL2VA References** 或 **Tela Ref2VA References**。 |
| **运行设置** | 显存预算、注意力模式、强制单窗和预览都在采样节点里。 | 通过 **Options** 接入可复用的运行、分窗和预览设置。**Tela Window Settings** 还能调整窗口长度、重叠帧数和混合模式。 |
| **工作流怎么选** | 已保存的 V1 工作流可以继续使用原来的节点和连线。 | 新建工作流时，如果要复用模型、素材或设置，可以从 V2 示例开始。 |

在 **Tela H3 Models** 里选择与采样节点匹配的 **主模型（FL2VA / Ref2VA）**、**文本编码器（Qwen3-VL 32B）**、处理画面帧的 **视频 VAE（H3）** 和处理音轨的 **音频 VAE（H3）**，按需接入 LoRA 链。采样节点接入 H3 latent 和字符串提示词。

截图中，一采按 **Runtime → Window → Preview → Options** 串联。可以按需接入其中任意几组设置。**Options** 留空时沿用默认值。

| 设置节点 | 参数 |
| --- | --- |
| **Tela Runtime Settings** | 显存预算、自定义预算、注意力模式、INT8 TileShare 和模型驻留。 |
| **Tela Window Settings** | 一采的窗口长度、重叠帧数、混合模式、RoPE、预热步数、继承帧数和强制单窗。长度和重叠量填 `0` 时由 Tela 决定。`warmup` 和自定义继承帧数需要 Tela v0.5.1 或更新版本。`res_multistep` 分窗时请选择 `pin`。 |
| **Tela Preview Settings** | 默认关闭。开启一采预览后可设置间隔、尺寸、动画和解码器。 |

## 两阶段采样的注意力对比

两个 Tela 采样节点的一采、二采都可以在高级选项中设置 **Attention**。`default` 沿用运行时选择。Tela v0.5.1 在明确指定 checkpoint 时默认使用密集注意力。`dense` 明确关闭 Spark-H3，`spark` 在运行时满足条件时启用 Spark-H3。短序列仍可能走密集注意力。 [Tela 参数说明](https://github.com/sfumato-ai/tela/blob/v0.5.1/docs/cli.md#L714-L715)

**两阶段速度实测。** Windows V9、RTX 5080、Tela v0.5.1，Tela 显存预算为 8 GB。同一条 Ref2VA 工作流生成 107 帧、24 fps，先以 864 × 480 一采，再把 latent 放大到 1152 × 640 后二采。一采用 Pika Ref2VA 搭配 `pika_6`，二采用 TaoMate 搭配 Euler 3 步、降噪 0.2。两个采样节点都选表中的 Attention 档位。用两组种子配对测试，第二组互换运行顺序，表中是两组平均值。

| 注意力 | 一采 DiT | 二采 DiT | 整条工作流 |
| --- | ---: | ---: | ---: |
| `dense` | 29.3 秒 | 28.0 秒 | 118.0 秒 |
| `spark` | 28.4 秒 | 23.1 秒 | 102.3 秒 |

开启 Spark 后，**整条工作流平均省 15.7 秒，约 13%**。DiT 的提速在二采更明显，一采耗时在两组里有波动。

## 采样设置

FL2VA 和 Ref2VA 的一采、二采都可以独立选择采样器和调度器。新选项保持默认值时，已保存的工作流沿用原有设置。

| 采样器 | 推荐起点 | 取舍 |
| --- | --- | --- |
| `euler` | 基础 H3 生成，或对已有 latent 做低降噪二采。TaoMate 示例用 3 步、降噪 0.2。 | 适合作为通用起点。基础模型生成通常比搭配加速 LoRA 要多跑几步。 |
| `lcm` | 明确推荐 LCM 的加速 LoRA。 | 步数和日程按对应 LoRA 的建议设置。 |
| `pika_6` | 对应的 Pika FL2VA 或 Ref2VA LoRA。 | 固定的 LCM 六步预设，降噪 1.0。 |
| `piflow` | 支持 pi-H3 适配器。 | [Tela 的 pi-H3 示例](https://github.com/sfumato-ai/tela/blob/v0.5.1/docs/cli.md#L450-L465) |
| `res_multistep` | 匹配的加速 LoRA，例如 LightX2V Ref2V 四步版。 | 使用 Tela ABI 5 运行时，通过 **KSamplerSelect** 接入。 |

### 自定义调度和接线

- **Scheduler** 在采样节点的高级选项里。用匹配的加速 LoRA 时，建议先用 `default`。想换日程，可选 `simple`、`karras`、`exponential` 等 ComfyUI 调度器，无需再加载一份模型。
- **Sigmas** 可接 **Manual Sigmas（自定义 Sigmas）** 或其他兼容的 ComfyUI `SIGMAS` 输出。接线后，序列优先于 **Scheduler**、**Steps** 和 **Denoise**。序列应在 `[0, 1]` 内严格递减，并以 `0` 结束。
- **Sampler Override** 可接设为 `euler`、`lcm` 或 `res_multistep` 的 **KSamplerSelect**。使用 Tela ABI 5 运行时时，可以用 `res_multistep` 搭配为它训练的 LoRA。它支持单窗和 `pin` 分窗，带参考视频的长片可能自动选到 `average`。遇到冲突时可以缩短片长、在显存足够时强制单窗，或切换至 Euler 等支持该模式的采样器。pi-H3 使用的 `piflow` 直接在 Tela 节点里选。[Tela 分窗和采样器说明](https://github.com/sfumato-ai/tela/blob/v0.5.8/docs/cli.md#long-videos--context-windows)
- **Audio Shift** 同时作用于一采和二采，默认值是 `3.0`。旧工作流缺少该字段时也使用 `3.0`。

### 实时预览和显存预算

- **Live Preview** 默认关闭。使用 Tela ABI 4 或 5 从 `empty latent` 开始采样时，打开它可显示**刷新间隔**（默认 1 秒）、**预览长边**（256 px）、**预览帧数**（1）和**预览解码器**。帧数大于 1 时会播放无声动画，并显示**播放帧率**（12 fps）。每次更新预览当前采样窗口。
- **Latent2RGB** 是默认预览解码器。把 `taeh3.safetensors` 放进 `models/vae_approx`，再从 **Preview Decoder** 选择它，即可在 CPU 上用 Tiny VAE 解码一小段预览。Tiny VAE 不可用时回退到 Latent2RGB。
- **VRAM Budget** 默认是 `auto`，也可选 `24gb` 和 `32gb`。**Custom VRAM Budget** 可填写 `7230mb` 等数值，填写后覆盖下拉值。Windows 上有工作流通过了 `3gb` 和 `4gb` 实测。低显存预算可能增加主机内存用量，本次 Linux RTX 3060 实例有 24 GiB 主机内存，`3gb` 测试时因主机内存不足中止。ComfyUI 的条件编码和 VAE 解码另有显存开销。

**安装要求**。Windows x64 或 Linux x86_64，需要支持 CUDA 的 NVIDIA 显卡和兼容驱动。 [Sfumato Tela 项目](https://github.com/sfumato-ai/tela)

### 模型驻留

使用 Tela v0.5.19 和兼容的 ComfyUI 显存管理时，**Automatic（自动）** 会在任务之间保留视频采样进程和模型，ComfyUI 需要显存时 Tela 可以释放。**Release After Run（运行后释放）** 在采样结束时关闭进程。**Follow Server Default（跟随服务器默认）** 默认使用自动策略，服务器设置 `MIE_TELA_RESIDENCY=release` 后默认运行完释放。

V2 在 **Tela Runtime Settings** 里设置 **Model Residency**，将 **Options** 输出同时接给一采、二采。V1 在采样节点的高级选项内设置。选项随工作流保存。较旧的 Tela 或不兼容的 ComfyUI 显存管理沿用每次采样独立启动进程的方式。

ComfyUI 的「卸载所有模型和缓存」也会释放 Tela，当前工作流里没有 Tela 节点时同样生效。正在采样的任务会先完成并写出结果。直接申请 GPU 显存的第三方节点仍可能先遇到显存不足。Tela 释放后可重新排队。

## Windows 安装

1. 在 **Mie V9 启动器**或 **ComfyUI Manager** 里通过 Git URL 安装 [MieMieeeee/ComfyUI-Mie-Tela](https://github.com/MieMieeeee/ComfyUI-Mie-Tela.git)。管理器会执行插件的安装脚本。部分 Manager 设置会等到下次启动 ComfyUI 时执行。
2. 安装器会下载并校验已验收的 Windows x64 官方包，目前为 **v0.5.19（cu128）**。运行时按版本保存在插件内的 `.runtime/`。
3. 启动 ComfyUI，添加 **Tela Check Runtime 🐑**，点击 **Check Runtime**。节点在当前 ComfyUI 服务器上检查运行时文件，并试启动 Tela 验证 CUDA。缺少运行时时，节点会提供官方下载和安装指引。显示 **Runtime ready** 后，导入示例工作流并选择模型和参考素材。

手工安装时，把仓库克隆到 `ComfyUI/custom_nodes`，再用 ComfyUI 自带的 Python 在插件目录执行 `python install.py`。以下命令适用于标准 Windows 便携版，请在插件目录执行。

```powershell
..\..\..\python_embeded\python.exe install.py
```

### 自动下载太慢或失败

1. 如果 Python 提示 TLS 证书错误或下载卡住，结束当前安装任务，下载当前插件支持的 `tela-windows-x86_64.zip`。文件名无 CUDA 后缀的归档就是 cu128 版。夸克网盘会持续更新 Windows 和 Linux 的离线包。 [Tela v0.5.19 官方发布页](https://github.com/sfumato-ai/tela/releases/tag/v0.5.19) · [夸克网盘离线包](https://pan.quark.cn/s/bdd6b7526ce2)
2. 保持 ZIP 原样，放到**插件根目录**，和 `install.py` 同级。之前的下载半成品无需手动清理。
3. 重启 ComfyUI。插件启动钩子会校验并解压根目录里的 ZIP。安装完成后，用 **Tela Check Runtime 🐑** 确认 Tela 可以启动。

## Linux 安装

1. 通过 **ComfyUI Manager** 安装插件，或将仓库克隆到 `ComfyUI/custom_nodes`。手动安装时，激活 ComfyUI 使用的 Python 环境，再在插件目录执行 `python install.py`。
2. 首次安装会下载并校验 **Tela v0.5.19（cu128）**。离线安装时，将 v0.5.19 的 `tela-linux-x86_64.tar.gz` 完整归档放到 `install.py` 同级目录，然后重启 ComfyUI。若 Python 环境下载时报 TLS 证书错误，也可按这个步骤离线安装。 [Tela v0.5.19 官方发布页](https://github.com/sfumato-ai/tela/releases/tag/v0.5.19) · [夸克网盘离线包](https://pan.quark.cn/s/bdd6b7526ce2)
3. 添加 **Tela Check Runtime 🐑**，点击 **Check Runtime**。确认 CUDA 初始化成功后，再运行工作流。

校验和解压成功后，安装器会删除本次使用的归档。清理失败时会在日志中提示归档路径，已安装的运行时仍可使用。

## 更新 Tela

Tela 从 v0.5.2 起更换了上游运行时许可，使用时请查看对应版本的条款。[Tela v0.5.1 许可](https://github.com/sfumato-ai/tela/blob/v0.5.1/LICENSE) · [Tela v0.5.8 BSL 1.1 许可](https://github.com/sfumato-ai/tela/blob/v0.5.8/LICENSE)

Windows 和 Linux 都可以通过 **Update Tela** 选择 CUDA 构建，默认沿用当前构建。首次安装使用 cu128。选择 cu134 需要 NVIDIA 驱动支持 CUDA 13.0 或以上（R580+）。插件会在下载前检测驱动，并在启用新运行时前验证 CUDA 能否初始化。离线更新 cu134 时，把对应平台的归档（`tela-windows-x86_64-cu134.zip` 或 `tela-linux-x86_64-cu134.tar.gz`）放到插件根目录，选择 cu134 后点 **Install selected build**。 [官方安装包和驱动要求](https://github.com/sfumato-ai/tela/releases/tag/v0.5.19)

在 **Tela Check Runtime 🐑** 节点点 **Update Tela**，或在插件目录运行 `python install.py --update`，即可安装当前插件清单里对应平台和 CUDA 构建的最新版本。ComfyUI Manager 日常更新插件时沿用当前仍在清单里的 Tela。切换运行时后，同一工作流会重新采样，固定种子的生成结果也可能变化。

如果新版跑某个工作流有问题，点 **Restore Previous Version** 恢复已安装的上一版本。这个选择会在重启后保留，下一次点 **Update Tela** 可以重新启用最新版。更新过程中即使关掉浏览器，ComfyUI 服务器仍会继续处理。重新打开页面后点 **Check Runtime** 可查看进度或当前启用的版本。

如果已经下载了清单内的最新归档，可以放到插件根目录并点 **Update Tela**。文件的 SHA-256 和清单匹配后即可安装。清单外的归档原样保留。手动管理也可以解压清单内的官方包，并在启动 ComfyUI 前把 `TELA_EXECUTABLE` 指向其中的可执行文件。

Tela v0.5.19 已在 Windows V9 通过 FL2VA、Ref2VA、两阶段采样和一采实时预览的 GPU 实测。Windows 的两个 CUDA 构建可以并存安装，通过 **Restore Previous Version** 切回之前的构建。

插件 v0.10.0 已在 Linux x86_64 的 ComfyUI V9 上通过 AV Latent 两阶段实测，使用 RTX 3080 和 Tela v0.5.8（cu128）。Ref2VA 一采输出 320 × 192，将 AV Latent 放大后由 FL2VA 二采输出 480 × 288。两个视频均为 22 帧、24 fps，解码后的 32 kHz PCM 音轨逐字节一致。

Tela v0.5.19 的两个 Linux 官方包已在 WSL2 的 Ubuntu 环境通过 SHA-256 校验、解包、H3 ABI 5 校验和 CLI 兼容性检查。原生 Linux GPU 工作流待验收。 [Tela v0.5.19 官方发布页](https://github.com/sfumato-ai/tela/releases/tag/v0.5.19)

**Check Runtime** 会显示实际使用的可执行文件、共享库、ABI 和 CUDA 状态。旧工作流可以继续使用原来的接线和保存值。在 ABI 4 下，原先开启 `vae_tileshare` 的工作流使用标准 INT8 解码。

旧版 **Tela Render 🐑** 节点需要 ComfyUI 进程的 PATH 能找到 `ffmpeg` 和 `ffprobe`。

## 节点

| 节点 | 用途 |
| --- | --- |
| **Tela Check Runtime 🐑** | 点击 **Check Runtime** 检查运行时文件、Tela 启动和 CUDA 初始化。 |
| **Tela Image 🐑** | 使用 MiniMax H3 Image 生成单张图片。选择 2D 图像 VAE 后，将 `IMAGE` 输出接入 **保存图像**。 |
| **Tela FL2VA Sampler 🐑** | 文生视频及首尾帧生成。可按需接 `First Frame` 和 `Last Frame`。 |
| **Tela Ref2VA Sampler 🐑** | 全能参考。接入有序参考图、参考视频和参考音频。 |
| **Tela Add LoRA 🐑** | 向 LoRA 栈添加一项，分别设置权重和应用方式。将最后一个节点的输出接到采样器。 |

两个采样器都支持 `empty latent` 一采和 `input latent` 二采。将解码后的 `IMAGE` 帧批次和 `AUDIO` 接入 **创建视频**，帧率设为 24，再接 **保存视频**。使用 VideoHelperSuite 时，把 **Video Combine** 的帧率设为 24，并打开 `save_output` 将成片保存到 ComfyUI 的输出目录。`video_latent` 可以接放大或下一阶段采样。

请分别选择模型、**Text Encoder**、**Video VAE** 和 **Audio VAE**。使用 `input latent` 时，Video VAE 需要能被 ComfyUI 加载。显存预算默认是 `auto`。

**INT8 TileShare** 可在 Tela v0.4.8（ABI 2）的 `empty latent` 模式下开启，默认关闭。开启后会改变相邻图块的处理方式，画面中可能出现块间接缝。使用 ABI 4 或 5 时，V2 会在提交采样时提示当前运行时不支持这个选项。原采样节点在这种情况下走标准 INT8 解码。

**Force Single Pass（强制不分段）** 默认关闭。在 `empty latent` 模式下开启后，Tela 会沿用所选显存预算，在一个窗口内采样整段视频。如果遇到显存不足，可以提高预算、降低分辨率或帧数，或者关闭此选项恢复自动分窗。控制台会显示分窗原因、窗口配置和逐窗提示词编码情况。

## 连接多个 LoRA 和参考素材

- **LoRA**。`lora_stack` 留空就加载 0 个 LoRA。需要多个时，依次将 **Tela Add LoRA 🐑** 的输出接到下一个的 `stack`，最后接入采样器（支持 `branch`、`fold`、`ref` 模式）。用 `pika_6` 时接入对应的 Pika FL2VA 或 Ref2VA LoRA。该预设固定为 6 步、降噪 1.0。
- **图片**。FL2VA 的 **First Frame** 和 **Last Frame** 分别指定片段的首帧和尾帧。Ref2VA 的 **Add Reference Picture** 每接一张就显示下一个插口，最多接 **9 张**。已接图片依次对应 `<Picture 1>`、`<Picture 2>` 等。
- **参考视频和音频**。**Reference Video (Ref2VA)** 接收一段引导视频，提示词用 `<Video 1>` 指代。接 `VIDEO` 时读取帧率并转为 24 fps。用 VideoHelperSuite 将其他帧率的素材载入为 `IMAGE` 时，请把 **force_rate** 设为 24。**Reference Audio (Ref2VA)** 需搭配参考图或引导视频。使用 Tela ABI 5 运行时，从 `empty latent` 开始采样可接最多三路独立参考音频。仅搭配参考图时，按接线顺序用 `<Audio 1>` 到 `<Audio 3>` 指代。只接一路独立参考音频时，它会替代引导视频伴音。接多路时，保留的视频伴音可能占用第一个音频编号。
- **Ref2VA 锁定首尾帧**。原版采样节点可接 **First Frame (Ref2VA)** 或 **Last Frame (Ref2VA)**，V2 在 **Tela Ref2VA References** 里接 **First Frame** 和 **Last Frame**。`empty latent` 模式下，Tela 把首尾帧追加在普通参考图之后并钉在指定帧上。普通参考图最多 9 张，仍从 `<Picture 1>` 开始编号。可以继续接入引导视频，也可在 **Persona Pack** 填已有 RefMod 的名称或路径。一采单独锁帧需要 Tela v0.5.1 或更新版本，与普通参考图混用需要 v0.5.8 或更新版本。`input latent` 模式下，ComfyUI 把首尾帧作为 H3 引导帧加进参考条件。**Persona Pack** 仅用于带锁帧的一采。
- **Keep Audio**。FL2VA 和 Ref2VA 在 `empty latent` 模式下会使用这条固定音轨。使用多路独立参考来生成新音频时，请断开此插口。选用 `input latent` 时，两个采样节点都会忽略此插口。

插件支持一段引导视频。使用 Tela v0.4.8 或 v0.5.1 时，插件支持一段独立参考音频。

## 模型文件

节点会读取 ComfyUI 的模型目录，以及 `extra_model_paths.yaml` 里配置的外置模型目录。

FL2VA 和 Ref2VA 节点都需在 **Text Encoder**、**Video VAE** 和 **Audio VAE** 下拉框中选择已登记的权重文件（推荐文件名见下表）。二采（`input latent`）由 ComfyUI 编码参考素材和解码输出帧。两阶段示例的一采和二采共用一份 INT8 ConvRot Video VAE。如果 ComfyUI 在二采时加载失败，在二采节点里换成 `minimax_h3_video_vae_fp16.safetensors`。工作流里单独的 **VAE Decode** 使用它连接的 VAE。

| ComfyUI 目录 | 文件 |
| --- | --- |
| `diffusion_models` | Tela 兼容的 H3 FL2VA 或 Ref2VA 视频 checkpoint。示例使用 Pruned INT8。 |
| `text_encoders` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
| `vae` | `minimax_h3_video_vae_int8_convrot.safetensors`、`minimax_h3_audio_vae_fp32.safetensors`。 |
| `loras` | 与采样配置匹配的 H3 LoRA。两阶段示例使用 Pika Ref2VA 和 TaoMate 3 步。 |
| `latent_upscale_models` | 两阶段工作流使用 `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`。 |

## 示例工作流

**图片生成。** 在 **Tela Image 🐑** 中选择 H3 Image 主模型、Qwen3-VL 文本编码器和 H3 2D 图像 VAE。示例使用 `minimax_h3_image_pruned_int8_convrot.safetensors`、`qwen3vl_32b_minimax_h3_int8_convrot.safetensors` 和 `minimax_h3_image_vae_fp16.safetensors`，输出 2048 × 2048，显存预算为 `8gb`，步数为 Auto。 [Tela H3 Image 工作流](example_workflows/Tela%20H3%20Image.json)

| 示例用途 | V1 | V2 |
| --- | --- | --- |
| **FL2VA 生成。** 输入提示词生成并保存视频，可按需接入首帧或尾帧。 | [V1 工作流](example_workflows/Tela%20FL2VA%20Sampler%20%F0%9F%90%91.json) | [V2 工作流](example_workflows/Tela%20FL2VA%20Sampler%20V2%20%F0%9F%90%91.json) |
| **FL2VA 实时预览和显存预算。** 自定义预算为 `7230mb`，把 **Preview Frames** 设为大于 1 可预览动作。 | [V1 工作流](example_workflows/Tela%20FL2VA%20Preview%20and%20VRAM%20Budget.json) | [V2 工作流](example_workflows/Tela%20FL2VA%20Preview%20and%20VRAM%20Budget%20V2.json) |
| **Ref2VA 全能参考。** 串联两个 LoRA，接入双图、引导视频，并通过 **Keep Audio** 保留独立音轨。 | [V1 工作流](example_workflows/Tela%20Ref2VA%20Sampler%20%F0%9F%90%91.json) | [V2 工作流](example_workflows/Tela%20Ref2VA%20Sampler%20V2%20%F0%9F%90%91.json) |
| **Ref2VA 三路参考音频。** 使用 `res_multistep`、自定义 SIGMAS 和匹配的 Ref2V 四步 LoRA。 | [V1 工作流](example_workflows/Tela%20Ref2VA%20Three%20Audio%20References%20and%20Sampler%20Override.json) | [V2 工作流](example_workflows/Tela%20Ref2VA%20Three%20Audio%20References%20and%20Sampler%20Override%20V2.json) |
| **H3 两阶段放大。** Pika Ref2VA 一采，用 H3 3D 放大模型放大 AV Latent，再用 TaoMate FL2VA 二采。成片保留一采音轨。 | [V1 工作流](example_workflows/Tela%20H3%20Two%20Stage.json) | [V2 工作流](example_workflows/Tela%20H3%20Two%20Stage%20V2.json) |
| **Ref2VA 首尾帧两阶段放大。** 两次采样都接两张参考图，首尾帧只在一采锁定。把 AV Latent 从 480 × 864 等比放大到 640 × 1152 后二采，成片保留一采音轨。需要 Tela v0.5.8 或更新版本。 | [V1 工作流](example_workflows/Tela%20Ref2VA%20First%20and%20Last%20Frames%20Two%20Stage.json) | [V2 工作流](example_workflows/Tela%20Ref2VA%20First%20and%20Last%20Frames%20Two%20Stage%20V2.json) |

导入后请按本机环境选择模型文件和参考素材。修改输出规格时，宽高取 32 的倍数，帧数取 `17 × n + 5`。

### 两阶段接线

1. **一采**。把 **Empty MiniMax H3 AV Latent** 接入 **Tela Ref2VA Sampler 🐑**，将起点设为 `empty latent`。示例用 `pika_6`、降噪 1.0，并用 **Tela Add LoRA 🐑** 接入 Pika。
2. **二采**。把一采节点的 **AV Latent** 经 **MiniMax H3 Latent Upscale With Model** 接入 **Tela FL2VA Sampler 🐑**，将起点设为 `input latent`。放大节点会保留音频 latent，二采会固定这段音频来细化画面。示例用 Euler 3 步、降噪 0.2，并接入 TaoMate。将二采图像和一采原始的 **AUDIO** 接入 **Create Video** 合成。

首尾帧示例的两次采样都用 **Ref2VA**。导入后替换首帧、尾帧和两张参考图。二采的首尾帧插口留空，让片头、片尾与相邻帧的过渡更自然。V2 为两次采样各接一个 **Tela Ref2VA References** 节点。

## 开发验证

在插件目录运行 `python -m unittest discover -s tests -v`。
