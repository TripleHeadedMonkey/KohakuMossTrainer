# Modified for THM Kohaku Toolkit compatibility; see THM_RUNTIME.md.
"""Train MOSS-Image (LyCORIS adapters or full finetune). Every knob is a global below.

kogine run scripts/train/moss.py --config configs/moss/recipes/recipes_lora_24g_bf16.py --set LR=2e-4
"""

from typing import Annotated

from kohakuengine import FormatArg

from kohakumoss.training.entry import run
from kohakumoss_common.knobs import prompt_list

# ===================== MODEL =====================
WEIGHTS = ""  # ComfyUI models folder (diffusion_models/ + text_encoders/ + vae/) | HF dir (transformer/ + text_encoder/ + vae/) | single DiT .safetensors (docs/guides/weights.md)
VARIANT = "base"  # "base" | "sft" (also picks the ComfyUI DiT file)
ARCH_OVERRIDES = {}  # MossArchConfig field overrides
TRANSFORMER = ""  # DiT: "" = WEIGHTS (ComfyUI folder: moss_image_<VARIANT>_int8_convrot, else _bf16; full FT: _bf16 first) | a file name under diffusion_models/ | a path
TEXT_ENCODER = ""  # "" = <WEIGHTS>/text_encoder (ComfyUI folder: qwen3.5_9b_int8_convrot, else _bf16, else _w4a8_gptq) | a file name under text_encoders/ | a path (Qwen3.5 dir or ComfyUI file)
PLATO_KEY = ""  # Optional frozen Qwen3.5-2B to MOSS 9B conditioning projection
PLATO_CONFIG = ""  # Hugging Face Qwen3.5-2B model directory (config and tokenizer)
TEXT_DEVICE = ""  # GPU the text encoder runs on ("" = the training device); "cpu" only with TEXT_CACHE="offline"
TEXT_ENCODE = {}  # TextEncoderPlan fields (docs/internals/text-encoder.md):
#   "memory": "auto" (default: fastest that fits next to the DiT step) | "resident" | "offload" (whole TE in per pass) | "ring" (layer ring; "stream" is accepted too)
#   "stream_resident": 2 (ring slots per layer kind), "pinned": True
#   "precision": "auto" (default: what the weights store; a ComfyUI int8 / W4A8 file keeps its bases) | "compute" | "int8" | "fp8" (weight-only) | "fp8_compute" | "mxfp8" (fp8 GEMMs, sm89+); "quant_group": 0 (per channel) | 64 | 128
#   "w4a8": "auto" (int8 decode when it fits resident next to the DiT step, else packed) | "int8" (decoded once) | "packed" (decoded per call): a ComfyUI W4A8 file
#   "stored": "" | a pre-quantized text-encoder file of that precision (scripts/export/text_quant.py; its stored bases attach at load)
#   "fp8_recipe": "row" | "tensor" | "block" (fp8_compute scaling)
#   "dtype": "auto" (bf16 where supported, else fp16) | "bf16" | "fp16"; "batch": 32 prompts / "max_tokens": 16384 tokens per kernel call
#   "layout": "packed" (varlen) | "padded" | "single"; "forward": "kernels" | "hf" (transformers modules; single / padded)
#   "ahead": 1 (TEXT_CACHE "online" / "off": host batches encoded per TE pass); "ahead_device": "host" | "device" (where results wait)
#   "kernels": {} (op -> backend, e.g. {"gated_delta_rule_varlen": "triton"})
# Sample prompts are encoded once at build; with TEXT_CACHE="offline" the TE is freed after that.
VAE = ""  # "" = <WEIGHTS>/vae (ComfyUI folder: flux2-vae_small, else flux2-vae) | a file name under vae/ | a path
ENCODE_DEVICES = ()  # encoder GPUs (e.g. (4, 5)): the text encoder + VAE run there in encoder processes fed by the main process; DEVICES only train (docs/internals/encode-feed.md)
ENCODE_DEPTH = 32  # encode feed: micro-batches each data stream keeps encoded ahead of its training ranks
ENCODE_CHUNK = 8  # encode feed: micro-batches per encoder request (one text-encoder call, one VAE call)
VAE_ENCODE = {}  # VaePlan fields (docs/internals/offload.md#vae):
#   "memory": "resident" (default) | "offload" (VAE in per pass) | "ring" (block rings; "stream" is accepted too) | "auto" | "cpu" (LATENT_CACHE="offline" only)
#   "batch": 1 (same-size images per encode call), "ahead": 1 (LATENT_CACHE "online" / "off": host batches encoded per VAE pass), "tile": False (tiled / sliced encode and decode)
#   "compile": "auto" (channels_last + torch.compile on a resident CUDA VAE) | "on" | "off"
VAE_DTYPE = (
    "auto"  # "auto" (bf16 where the card has it, else fp16) | "bf16" | "fp16" | "fp32"
)
TRAIN_TEXT_REFINER = False  # adapters/full FT also on the 2 text-refiner blocks
TRAIN_QWEN_TEXT = False  # experimental live Qwen 3.5 adapter training
QWEN_TEXT_ONLY = False
QWEN_TEXT_ALGO = 'lora'  # lora | loha
QWEN_TEXT_RANK = 8
QWEN_TEXT_ALPHA = 8.0
EDIT_TRAINING = False  # experimental paired edit training using edit_pairs JSONL sources
EDIT_SAMPLE_IMAGES = ()  # one reference image, or one per sample prompt

# ===================== DATA =====================
DATASETS = (
    []
)  # [{"source": "kohya" | "folder" | "jsonl" | "parquet" | "webdataset" | "moss_shard", "path": ..., "weight": 1.0, ...}]
RESOLUTION_MODE = "resize"  # "resize" (native aspect, area ~= TARGET_AREA) | "bucket" | "shifted_square" | "square_crop"
TARGET_AREA = 1024 * 1024  # pixels
RESOLUTION_SCHEDULE = []  # optional zero-based optimizer steps, e.g. [(0, 512), (50, 768), (100, 1024)]
KANDINSKY_UPSCALE = False  # cache images below their scheduled target before loading the training model
KANDINSKY_PYTHON = ''  # Optional; supply a local path in the training config.
KANDINSKY_MODEL = ''  # Optional; supply a local path in the training config.
KANDINSKY_WEIGHTS = ''  # Optional; supply a local path in the training config.
KANDINSKY_REVISION = 'local-q8'  # used for cache identity; ignored by the local GGUF loader
KANDINSKY_CREATIVITY = 1  # 0..8; lower is more conservative
CAPTION_PRIORITY_SCHEDULE = []  # e.g. [(0, {'full':1}), (50, {'full':1, 'condensed':1, 'tags':1})]
GROUPED_CAPTION_VIEWS = None  # opt-in: three resolution/caption pairs; the highest equals TARGET_AREA**0.5
ALLOW_GROUPED_CAPTION_REASSIGN = False  # allow caption-only changes when explicitly resuming
CAPTION_PRIORITY_TRIGGER = ''  # needed only when the trigger branch has nonzero weight
SIZE_STEP = 16  # pixel multiple (VAE /8 x patchify 2)
ASPECT_RANGE = (0.25, 4.0)  # min, max width/height
UPSCALE = "never"  # "never" | "to_area"
BATCHING = "tokens"  # "tokens" (greedy concat to MAX_TOKENS) | "tokens_ffd" | "count" (BATCH_SIZE)
MAX_TOKENS = 16384  # target joint tokens (image + text) per batch per rank
OVERLONG = "drop"  # sample longer than MAX_TOKENS: "drop" | "truncate_text" | "drop_tokens" (random image-token drop)
BATCH_SIZE = 4  # BATCHING="count": samples per batch per rank
MAX_SAMPLES = 0  # cap on samples per token batch; 0 = none (pipeline needs > 0)
TOKEN_BUDGET = "estimate"  # "estimate" (caption char columns) | "render" (each sampled caption) | "exact" (cached text lengths only; pipeline needs it)
CAPTION = {"template": "tags", "keep": ["artist"], "shuffle": True, "tag_dropout": 0.0}
TEXT_DROP = 0.1  # probability a sample uses the empty-prompt embedding
LATENT_CACHE = "offline"  # "off" | "offline" | "online"
TEXT_CACHE = "offline"  # "off" | "offline" | "online"
CACHE_DIR = ""  # "" = <dataset>/cache; directory for latent / text vaults
CACHE_DTYPE = "bf16"  # "bf16" | "fp16" | "fp32" | "fp8"
CAPTION_VARIANTS = 4  # cached caption renderings per image
FLIP = False  # horizontal flip augmentation
CROP = "center"  # "center" | "random" (offline latent caches need "center")
PLANNER_KWARGS = (
    {}
)  # override derived planner arguments, e.g. {"window": 64, "drop_last": True}
LATENT_ENCODER_ID = "flux2-vae"  # latent cache key: which VAE encoded the vault
LATENT_DRAW = "mode"  # VAE latent draw, part of the latent cache key: "mode" | "sample"
TEXT_ENCODER_ID = "qwen3.5-9b"  # text cache key: which text encoder encoded the vault
BACKGROUND = "white"  # fill colour for transparent images
RESAMPLE = "lanczos"  # image resize filter
TEXT_CHARS_PER_TOKEN = 3.5  # caption length estimate when no cached length exists
TEXT_OVERHEAD_TOKENS = 12  # chat-template tokens added to every caption estimate
MAX_TEXT_TOKENS = 4096  # cap on a caption's text tokens in planning
PREFETCH = 2  # batches prefetched per loader worker
PIN_MEMORY = True  # pin host batches for async H2D copies
NUM_WORKERS = 4
DATA_RESCAN = False  # catalog cache: False (re-probe changed / new files) | True (re-probe all) | "never" (the cached catalog as is)
DATA_SCAN_WORKERS = 8  # worker processes probing image headers on a (re)scan
DATA_WAIT = 3600.0  # seconds a non-writer rank waits for the catalog writer
DATA_BALANCE = False  # deal each step's batches to ranks by estimated cost (multi-rank)
SEED = 0
FIXED_IMAGE_NOISE = False  # reuse an image-specific noise tensor across training steps
STATIC_NOISE_FILE = ''  # optional ComfyUI-exported .safetensors noise, reused for every image
STATIC_NOISE_FIT = 'strict'  # strict | center_crop (never resize or tile noise)
CLEAN_END_SHARE = ''  # off | P | A:N:B | A:H:B:E | A:H:B:E:R (FizGig syntax)
CLEAN_END_STEPS_PER_EPOCH = 0  # optimizer steps per epoch; required with CLEAN_END_SHARE
DOP_ENABLED = False  # differential output preservation on trigger-free captions
DOP_TRIGGER = ''  # comma-separated triggers
DOP_CLASS = ''  # replacement class per trigger, one for all, or empty to remove
DOP_WEIGHT = 1.0
DOP_EVERY = 1
MASKED_TRAINING = False  # load <image>-masklabel.png sidecars
MASK_FLOOR = 0.1  # pixels outside the mask count at least this much
MASK_PRIOR_WEIGHT = 0.0  # match the original unadapted training model outside masks
ELEMENT_BOOST = False  # boost detected faces or heads during early training
ELEMENT_BOOST_AREA = 'head'  # head | face | person | no_clothes | body_clothes | body | clothes | not_faces | background
ELEMENT_BOOST_WEIGHT = 9.0
ELEMENT_BOOST_STEPS_PER_EPOCH = 0  # required when ELEMENT_BOOST is enabled
ELEMENT_BOOST_DETECTOR_PYTHON = ''  # Python from an installed FizGig environment

# ===================== ADAPTER =====================
ALGO = "lora"  # "lora" | "locon" | "loha" | "lokr" | "oft" | "boft" | "glora" | "ia3" | "dylora" | "tlora" | "full"
PRESET = "attn-mlp"  # base "attn" | "attn-mlp" | "full-block" | "all", + modifiers "+text-refiner" "+modulation" "+embed"; or a LyCORIS-style toml path
DIM = 32
ALPHA = 32.0
ALGO_KWARGS = (
    {}
)  # e.g. {"factor": 8} for lokr, {"constraint": 0.0} for oft (DIM is the OFT block size)
DORA = False
DORA_DETACH = False  # True detaches the DoRA weight norm in training (the DoRA layers then run LyCORIS's unfused path)
DROPOUT = {"input": 0.0, "rank": 0.0, "module": 0.0}
ADAPTER_MODE = "bypass"  # "bypass" | "merge"
LORAPLUS_RATIO = 1.0  # lr ratio of up / down factors (LoRA+); 1.0 = off
TRAIN_NORMS = False

# ===================== OBJECTIVE =====================
# ComfyUI positive conditioning graph; off leaves original embeddings untouched.
# blend 0.25 matches the final ConditioningAverage's conditioning_to_strength.
POSITIVE_CONTRAST_ENABLED = False
POSITIVE_CONTRAST = 1.5
# Optional [completed_optimizer_step, strength] keyframes; empty preserves scalar behavior.
POSITIVE_CONTRAST_SCHEDULE = ()
POSITIVE_CONTRAST_BLEND = 0.25
POSITIVE_CONTRAST_BLEND_LEFT = 0.15
POSITIVE_CONTRAST_BLEND_RIGHT = 0.35
# Experimental frozen-teacher SDA; TEACHER="weights" uses the starting checkpoint.
SDA_ENABLED = False
SDA_ANCHOR_WEIGHT = 1.0
SDA_DIVERSITY_WEIGHT = 0.1
SDA_HUBER_DELTA = 0.08
SDA_POOL_KERNEL = 8
SDA_SKIP_THRESHOLD = 0.15  # skip diversity below this sigma; 0 disables skipping
# Match a frozen teacher's prediction for the encoded blank prompt. 0 disables.
BLANK_PRESERVE_WEIGHT = 0.0
TIMESTEP = "moss"  # "moss" | "uniform" | "logit_normal" | "aitk_sigmoid" (AI Toolkit sigmoid table + content/style)
TIMESTEP_KWARGS = {
    "mu": -1.09,
    "s": 0.95,
    "shift": 1.0,
    "cutoff": 0.95,
    "uniform_mix": 0.01,
}
LOSS = "mse"  # "mse" | "huber" | "l1" | "masked_mse" (needs a per-token loss mask)
LOSS_KWARGS = {}
WEIGHTING = "none"  # "none" | "x0" | "eps"
# residual-stream penalties on the joint block outputs (docs/concepts/training.md#stream-penalties):
#   "concentration": {"weight": 0.01, "k": 32} (top-k channel share of the energy)
#   "peak": {"weight": 0.02, "cap": 32768, "top": 1e-4, "tau": 0.25, "sigma": "sigma"}
#     (soft hinge on each sample's top-`top` |x| per block, original units, weighted by
#     "sigma" | "one_minus_sigma" | "none")
#   "rms": {"weight": 1e-3, "target": 1.0, "sigma": "none"}
#     ((R / target - 1)^2 per block, R the sample's whole-stream RMS, original units)
#   "write": {"weight": 5e-3, "target": 0.5, "parts": "both", "anneal": 2000, "start": 0}
#     (relu(share - tau)^2 of each attention / FFN write's top-k share, tau 1 -> target)
STREAM_LOSS = {}
CONCENTRATION_LOSS = {}  # the "concentration" term alone (set one of the two)
STREAM_LOSS_PROBE = 0  # every N steps: per-term gradient norms + cosines; 0 = off
HARD_WEIGHT = 1.0  # weight of the data loss
# distillation towards a frozen teacher DiT (docs/concepts/training.md#distillation)
TEACHER = ""  # "" = off | "weights" (the run's own DiT file) | a DiT path
DISTILL_WEIGHT = 0.0  # weight of the teacher loss (> 0 with a TEACHER)
DISTILL_WEIGHTING = ""  # sigma weighting of the teacher loss; "" = WEIGHTING
TEACHER_PRECISION = "auto"  # teacher base: "auto" | "mxfp8" | "fp8_compute" | ...
TEACHER_STREAM = "compute"  # teacher residual streams: "compute" | "fp32"

# ===================== OPTIM =====================
OPTIMIZER = "adamw"  # "adamw" | "adamw16" | "adamw8bit" | "adamw8bit_kernel" | "muon" | "prodigy" | "schedule_free" | "automagic3"
OPTIMIZER_KWARGS = {}
LR = 1e-4
BETAS = (0.9, 0.95)
EPS = 1e-8
WEIGHT_DECAY = 0.01
WD_RULES = "moss"  # "moss" (wd on 2-D weights only, decay-to-one on last q/k norm) | "none" | "all"
WD_TARGET = "zero"  # decay to "zero" | "start" (the run's start weights; full FT)
OUTLIER_DECAY = (
    {}
)  # full FT: p -= lr * rate * sign(p) * relu(|p| - cap * r0); e.g. {"rate": 5.0, "cap": 16.0, "cap_start": 64.0, "cap_anneal": 5000, "warmup": 1000}
SCHEDULE = {"mode": "cosine", "warmup": 100, "end": -1}  # AnySchedule config
GRAD_CLIP = 1.0
STEP_SYNC = "step"  # "step" (host sync every step) | "deferred" (skip decided on the device; host values every gcd(LOG_EVERY, METRICS_EVERY) steps; EMA = 0)
EMA = 0.0  # 0 = off; e.g. 0.9999

# ===================== PRECISION =====================
PRECISION = "bf16"  # "bf16" | "fp16" | "auto" (bf16 where supported, else fp16)
KEEP_FP32 = ("time_embedding", "shared_block_modulation", "video_head_modulation")
FP16_FIX = "none"  # "none" (also for an fp16-fix WEIGHTS file) | "online" (runtime factors) | "fp32_residual"
FP16_FIX_KWARGS = (
    {}
)  # e.g. {"c": 1 / 16, "s_attn": 1.0, "s_ffn": 1.0, "eps": "stock"}; base needs c = 1/16

# ===================== MEMORY =====================
MEMORY_PROFILE = "balanced"  # catalog profile | speed | balanced | low | minimal | full-preserve | auto | manual
MEMORY_AUTO_FORCE = False  # "auto" with no profile that fits: False = error, True = run the last one anyway (WARNING)
STEP_RELEASE = "none"  # between-step release of free cached device memory: "none" (the allocator keeps its cached blocks between steps) | "empty_cache" (every step; synchronises) | N (every N steps)
# MEMORY_PROFILE="manual": the knobs below set the plan (None = the default in brackets); with a profile they must stay None.
CHECKPOINT = (
    None  # "none" | "block" | "sub-block" | "selective" | "partial:<fraction>"  [block]
)
STREAM = None  # block weights: "off" (resident) | "ring" (frozen base streamed) | "swap" (full FT, host masters)  [off]
STREAM_RESIDENT = None  # device block slots when streaming (>= 2)  [0]
PINNED = None  # pinned host memory for every offload (False: pageable, staged copies)  [True]
ACT_OFFLOAD = (
    None  # saved activations to host memory between forward and backward  [False]
)
OPTIM_STATE = None  # AdamW state placement: "gpu" | "stream" (host, streamed per parameter) | "cpu" (host update)  [gpu]
GRAD_OFFLOAD = (
    None  # gradients summed in host fp32 across GRAD_ACC micro-batches  [False]
)
FUSED_STEP = None  # optimiser step per parameter inside backward  [False]
# Base precision, independent of the memory profile:
BASE_PRECISION = None  # frozen base: "auto" (what the DiT file stores: an int8 ConvRot file trains on its int8 bases) | "compute" (16-bit; a quantized file dequantized, the full-FT escape) | "int8" | "fp8" | "fp8_compute" | "mxfp8" | "quant" (fp8 on sm89+, else int8)  [auto]
FP8_RECIPE = None  # fp8_compute scaling: "tensor" | "row" | "block"  [row]
FP8_DGRAD = (
    None  # fp8 bases: "fp8" (W^T copy, fp8 input-gradient GEMM) | "16bit"  [fp8]
)
INT8_COMPUTE = None  # int8 bases run int8 GEMMs (activations quantized per row), not weight-only; CUDA  [False]
INT8_DGRAD = None  # int8 compute input gradient: "int8" | "16bit"  [int8]
MEMORY_OVERRIDES = (
    {}
)  # any MemoryPlan field, e.g. {"checkpoint": "sub-block", "stream": "ring"}
# frozen-base precision: BASE_PRECISION / FP8_RECIPE / FP8_DGRAD / INT8_COMPUTE / INT8_DGRAD above (docs/internals/quant-kernels.md)

# ===================== PARALLEL =====================
PARALLEL = "none"  # "none" | "ddp" | "fsdp" | "pipeline" | "threaded"
DIST_BACKEND = "auto"  # "auto" (nccl on CUDA, xccl on XPU, gloo otherwise; xccl only through auto) | "nccl" | "gloo"
DEVICES = (0,)
PIPELINE_SCHEDULE = "1f1b"  # "gpipe" | "1f1b" | "interleaved-1f1b" | "looped-bfs" | "interleaved-zb" | "zbv" | "dualpipe-v"; threaded: "gpipe" | "async"
PIPELINE_SPLIT = "measured"  # stage split: "measured" | "flops" | "even" | layers per stage, e.g. (11, 10, 11, 10)
MICROBATCHES = 4
FSDP_REDUCE = "step"  # fsdp with GRAD_ACC > 1: "step" (one reduce-scatter per step; unsharded gradients held over the micro-batches) | "micro" (reduce-scatter every micro-batch; sharded gradients only)
FSDP_RESHARD = "forward"  # fsdp block parameters: "forward" (ZeRO-3: freed after each block's forward, gathered again in backward) | "backward" (ZeRO-2: held unsharded from the forward gather through backward; one gather per micro-batch)
DDP_BACKEND = "kohakumoss"  # ddp: "kohakumoss" (the project's reducers, every memory plan) | "torch" (stock torch DDP, the A / B baseline; plans that keep gradients on the device until the step)
DDP_REDUCE_DTYPE = "fp32"  # ddp gradient sums: "fp32" | "param" | "bf16"
DDP_BUCKET_MB = 25  # ddp (kohakumoss reducers): MiB per all-reduce bucket
DIST_TIMEOUT = 900  # seconds a collective of the step loop / the build waits for every rank (>= 2x the image-read retry budget)
DIST_GATE_TIMEOUT = 7200  # seconds a store gate waits for rank-0-only or per-rank work (catalog scan, kernel tuning, the auto plan, the data / prewarm barriers, checkpoint saves, the sample grid)
DIST_BIND = "lazy"  # nccl / xccl process group: "lazy" (communicators on first use) | "device" (bound to the rank's device at init; the pipeline stays lazy)

# ===================== KERNELS =====================
TRAIN_ATTENTION_BACKEND = "preset"
ALLOW_RESUME_ATTENTION_CHANGE = False
KERNELS = (
    {}
)  # op -> backend, e.g. {"attention_varlen": "triton", "lycoris": "torch"}; empty = arch priority
TUNE = "table"  # "table" (stored decisions; missing ones tuned in the prewarm before step 0, then stored) | "off" (stored decisions, else fixed defaults; nothing timed)
RETUNE_STEPS = 3  # TUNE="table": the kernel-vs-compile retune runs after each of the first N steps; after them no kernel-vs-compile shape is queued, and outside the first sample grid's first sampler step a new shape binds untimed
COMPILE = "off"  # "off" | "block" | "model"

# ===================== RUNTIME =====================
DRIVER = "native"  # deprecated: every run uses the native loop ("lightning" warns)
STEPS = 1000
GRAD_ACC = 1
OUTPUT_DIR = "runs/moss"
RUN_NAME = ""

# ===================== LOGGING =====================
LOGGER = "console"  # "console" | "wandb"
PROJECT = "kohakumoss"
LOG_EVERY = 10  # console step line every N steps (and the first / last)
METRICS_EVERY: int | None = (
    None  # sink rows every N steps (+ first / last); None = LOG_EVERY
)
METRICS_LEVEL = "train"  # "train" (loss, lr, norms, throughput, stream terms) | "bench" (+ encoder / transfer / feed shares, VRAM peaks) | "debug" (+ device-use breakdown)
PROGRESS = True  # tqdm bar over STEPS on a TTY (or FORCE_COLOR=1), at INFO
NONFINITE_PATIENCE = 8  # stop after N non-finite steps at the loss-scale floor, or N steps with the same non-finite parameters; 0 = off
TRACE_STEPS = ()  # (first, last): torch.profiler over steps first+1..last on every rank -> <output>/ranks/
PROFILE_STEPS = ()  # (first, last): cudaProfilerStart / Stop around steps first+1..last (ncu --profile-from-start off, nsys --capture-range=cudaProfilerApi)

# ===================== SAMPLING =====================
SAMPLE_PROMPTS: Annotated[list, FormatArg(prompt_list)] = (
    []
)  # a bare string is one prompt
SAMPLE_NEGATIVE = ""
SAMPLE_EVERY = 0  # steps; 0 = off
SAMPLE_STEPS = 50
SAMPLE_CFG = 3.0
SAMPLE_SHIFT = 5.0
SAMPLE_SKIP_LAYERS = (22,)
SAMPLE_SIZE = (1024, 1024)
SAMPLE_SEEDS = (0,)
SAMPLE_BATCH = 4  # prompts per packed varlen sampling forward (mixed sizes); 0 = all
SAMPLE_COLUMNS = 0  # images per row of each step's sample sheet; 0 = no sheet
SAMPLE_AT_START = False  # also sample before a fresh run's first step (step 0)
VALIDATE_EVERY = 0  # steps; 0 = off
VALIDATION = {}  # {"datasets": [...], "sigmas": [...], "seed": 0}

# ===================== CHECKPOINT / EXPORT =====================
SAVE_EVERY = 500  # steps; 0 = off
SAVE_MINUTES = (
    0  # also a checkpoint every N minutes (checked every LOG_EVERY steps); 0 = off
)
KEEP_LAST = 3
FINAL_CHECKPOINT = "auto"  # resume checkpoint at the run's end: "auto" = when SAVE_EVERY or SAVE_MINUTES is on | True | False (exports are always written)
RESUME = ""  # checkpoint dir | "latest"
INIT_FROM = ""  # checkpoint dir whose trainable weights start a fresh run
SAVE_FORMAT = "comfy"  # exports: "comfy" (ComfyUI LyCORIS file; full FT: one ComfyUI DiT file) | "hf" (LyCORIS file with diffusers keys; full FT: the diffusers folder) | "both" | "none"
SAVE_MERGED = False  # adapters: also the merged DiT in SAVE_FORMAT (ComfyUI single file / diffusers folder)
SAVE_FUSED_QKV = False  # comfy files: False (separate q / k / v keys) | True (joint q/k/v as one proj.qkv) | "auto" (as the DiT file stores them; the Comfy-Org files are fused)
CHECKPOINT_EXPORT = True  # also write the exports into every checkpoint's export/ (their size is logged at build)
EXPORT_FORMATS = None  # None | the older spelling: ("comfy" | "lycoris" | "merged" | "diffusers", ...) -> SAVE_FORMAT / SAVE_MERGED


def main():
    return run(globals())


if __name__ == "__main__":
    main()
