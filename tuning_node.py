"""Tela Tuning Settings: Tela's performance, precision and reference token options for the H3 nodes."""
from comfy_api.latest import io

from .runtime_tuning import (
    ATTENTION_PRECISIONS, CUDA_GRAPH_MODES, DECODER_PRECISIONS, H3_BLOCK_COUNT, QKV_CHUNK_DEFAULT_ROWS,
    QKV_CHUNK_MAX_ROWS, QKV_CHUNK_STEP, REF_CACHE_MODES, REF_TOKEN_DEFAULTS, REUSE_MAX_ANCHOR, REUSE_SCHEDULES,
    SPARK_DEFAULTS, SPARK_MAX_MIN_ROWS, TEXT_QUANTS, tuning_values,
)
from .sampler_v2 import settings_schema


class TelaTuningSettings(io.ComfyNode):
    """Every control starts at "default", which sends nothing."""

    @classmethod
    def define_schema(cls):
        schema = settings_schema("MieTelaTuningSettings", "Tela Tuning Settings", [
            io.Combo.Input("cuda_graph", display_name="CUDA Graph", options=list(CUDA_GRAPH_MODES), default="default",
                           optional=True,
                           tooltip="Tela's --cuda-graph. auto lets Tela decide, on captures whenever the render allows "
                                   "it (not while DiT blocks are streamed), off always runs eagerly. The output is the "
                                   "same either way."),
            io.DynamicCombo.Input("qkv_chunk", display_name="QKV Chunk", optional=True, options=[
                io.DynamicCombo.Option("default", []),
                io.DynamicCombo.Option("auto", []),
                io.DynamicCombo.Option("off", []),
                io.DynamicCombo.Option("Custom", [
                    io.Int.Input("rows", display_name="Rows", min=QKV_CHUNK_STEP, max=QKV_CHUNK_MAX_ROWS,
                                 step=QKV_CHUNK_STEP, default=QKV_CHUNK_DEFAULT_ROWS,
                                 tooltip="Rows per chunk, a multiple of 64. Smaller chunks lower the VRAM peak on long "
                                         "clips."),
                ]),
            ], tooltip="Tela's --qkv-chunk. auto lets Tela choose the chunk size, off runs the projection in one piece. "
                       "Tela chooses by free VRAM and the size changes the picture, so set Custom for repeatable frames."),
            io.DynamicCombo.Input("spark_tuning", display_name="Spark Tuning", optional=True, options=[
                io.DynamicCombo.Option("default", []),
                io.DynamicCombo.Option("Custom", [
                    io.Float.Input("topk", display_name="Top-K", min=0.01, max=0.99, step=0.01,
                                   default=SPARK_DEFAULTS["topk"],
                                   tooltip="Fraction of the video tiles each query attends to (Tela default 0.2)."),
                    io.Float.Input("warmup", display_name="Warmup", min=0.0, max=1.0, step=0.01,
                                   default=SPARK_DEFAULTS["warmup"],
                                   tooltip="Fraction of the steps that run dense before sparse attention starts "
                                           "(Tela default 0.2; 0 disables the warmup)."),
                    io.Int.Input("min_rows", display_name="Min Rows", min=0, max=SPARK_MAX_MIN_ROWS,
                                 default=SPARK_DEFAULTS["min_rows"],
                                 tooltip="Layouts with fewer rows run dense (Tela default 12288; 0 removes the "
                                         "threshold, but very small clips still run dense)."),
                ]),
            ], tooltip="Tela's --spark-topk, --spark-warmup and --spark-min-rows for Attention spark. Custom sends all "
                       "three values; Tela then also applies the warmup to the second pass of M+N and RefVSR. Set "
                       "Stage 2 Spark Warmup to Custom 0 to skip it there (Tela v0.6.1+)."),
            io.DynamicCombo.Input("reuse", display_name="Block Reuse", optional=True, options=[
                io.DynamicCombo.Option("default", []),
                io.DynamicCombo.Option("on", [
                    io.Int.Input("blocks", display_name="Blocks (0 = Tela default)", min=0, max=H3_BLOCK_COUNT, default=0,
                                 tooltip="DiT blocks whose KV is reused across steps. 0 keeps Tela's 60%."),
                    io.Int.Input("anchor", display_name="Anchor Step", min=0, max=REUSE_MAX_ANCHOR, default=0,
                                 tooltip="First step that takes part in the reuse; earlier steps run in full."),
                    io.Combo.Input("schedule", display_name="Schedule", options=list(REUSE_SCHEDULES), default="default",
                                   tooltip="flat keeps the block count constant; adaptive ramps it across the steps and "
                                           "ignores Blocks."),
                ]),
                io.DynamicCombo.Option("off", []),
            ], tooltip="Tela's --reuse, block-level KV reuse across steps. It covers only the tokens of reference "
                       "pictures, the guide video and reference audio, so it changes nothing without them. on also "
                       "switches Step Cache to reuse when it is off; off disables the reuse, except the one that "
                       "Reference Tokens pcrg turns on. Tela skips it in windowed renders, with Spectral and with Step "
                       "Cache liteca."),
            io.Combo.Input("attention_precision", display_name="Attention Precision", options=list(ATTENTION_PRECISIONS),
                           default="default", optional=True,
                           tooltip="Tela defaults to fp8 or int8 for your GPU. fp4 requires Blackwell and Tela v0.5.1+. "
                                   "In one contributor's RTX 5080 test (Tela v0.6.1, 960×544, 124 frames), fp4 sampled "
                                   "about 12% faster than fp8 and looked slightly softer. Results vary. "
                                   "f16 sets --quant attn-dense=f16 for dense attention only. It leaves Spark unchanged.\n"
                                   "Tela 默认按显卡选择 fp8 或 int8。fp4 需要 Blackwell 显卡和 Tela v0.5.1 及以上版本。"
                                   "贡献者在 RTX 5080 上测试（Tela v0.6.1、960×544、124 帧）时，fp4 比 fp8 采样快约 12%，"
                                   "画面略微偏软。实际表现因配置而异。"
                                   "f16 仅设置 Dense 注意力精度，不改变 Spark 设置。"),
            io.Combo.Input("decoder_precision", display_name="Video Decoder Precision", options=list(DECODER_PRECISIONS),
                           default="default", optional=True,
                           tooltip="Tela's --quant vae-video-dec= for the selected Video VAE (Tela v0.5.8+, fp16 "
                                   "v0.5.22+). int8, int8:bf16 and int4 need the INT8 VAE file, fp16 the FP16 one. "
                                   "int4 trades decode quality for VRAM and needs an RTX 30 or 40 GPU."),
            io.Combo.Input("text_quant", display_name="Text Encoder Precision", options=list(TEXT_QUANTS),
                           default="default", optional=True,
                           tooltip="Tela's --quant text= for the selected Text Encoder. Tela reads the precision from the "
                                   "file; set this only to force a path such as w4a16 (Tela v0.5.22+)."),
            io.DynamicCombo.Input("ref_tokens", display_name="Reference Tokens", optional=True, options=[
                io.DynamicCombo.Option("default", []),
                io.DynamicCombo.Option("full", []),
                io.DynamicCombo.Option("codec", [
                    io.Float.Input("codec_drop", display_name="Drop", min=0.01, max=0.99, step=0.01,
                                   default=REF_TOKEN_DEFAULTS["drop"],
                                   tooltip="At least this fraction of the guide-video tokens is dropped (Tela default "
                                           "0.70)."),
                ]),
                io.DynamicCombo.Option("pcrg", [
                    io.Float.Input("pcrg_drop", display_name="Drop", min=0.01, max=0.99, step=0.01,
                                   default=REF_TOKEN_DEFAULTS["drop"],
                                   tooltip="Fraction of guide-video tokens treated as redundant (Tela default 0.70)."),
                    io.Float.Input("pcrg_sigma", display_name="Sigma", min=0.0, max=1.0, step=0.01,
                                   default=REF_TOKEN_DEFAULTS["sigma"],
                                   tooltip="Redundant tokens whose prompt relevance is above this are cached instead of "
                                           "dropped (Tela default 0.40)."),
                ]),
            ], tooltip="Tela's --ref-tokens. With a guide video, codec prunes the tokens of the video and of the "
                       "reference pictures, pcrg those of the video only. codec needs the CodecOPSD LoRA with Apply Mode "
                       "ref, pcrg needs no LoRA. Tela rejects pruning in windowed renders. Refinement does not use it. "
                       "From Tela v0.6.1 on, codec also prunes reference pictures without a guide video, but not in "
                       "windows. Drop applies to the video only."),
            io.Combo.Input("ref_cache", display_name="Reference Cache", options=list(REF_CACHE_MODES), default="default",
                           optional=True,
                           tooltip="Tela's --ref-cache (Tela v0.5.1+): caches the reference tokens across steps. auto lets "
                                   "Tela decide by their share of the sequence, dna caches at any share. Tela skips it in "
                                   "windowed renders, with Spectral and with Step Cache liteca."),
        ])
        schema.description = ("Performance, precision and reference token options of Tela for the H3 nodes. Every control "
                              "starts at default, which sends nothing and leaves the choice to Tela. Chain it with the "
                              "other Tela settings nodes.")
        return schema

    @classmethod
    def execute(cls, options=None, **settings):
        return io.NodeOutput({**(options or {}), **tuning_values(settings)})
