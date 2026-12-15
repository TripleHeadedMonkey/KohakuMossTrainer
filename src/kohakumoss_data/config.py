# Modified for THM Kohaku Toolkit compatibility; see THM_RUNTIME.md.
"""DataConfig: every data knob (lower-case names of the train-script globals)."""

import os
from dataclasses import dataclass, field

from kohakumoss_common.typecheck import describe, mismatches
from kohakumoss_data.cache.store import STORAGE
from kohakumoss_data.cache.tensor_cache import MODES
from kohakumoss_data.loader.decode import BACKGROUNDS, RESAMPLE
from kohakumoss_data.registry import CAPTIONS, PLANNERS, SOURCES
from kohakumoss_data.resolution.batching import BATCHINGS
from kohakumoss_data.resolution.geometry import LATENT_FACTOR
from kohakumoss_data.resolution.overlong import OVERLONG
from kohakumoss_data.scan.runner import RESCAN

TOKEN_BUDGETS = ("estimate", "render", "exact")


@dataclass
class DataConfig:
    """Every data knob; `datasets` items are `{"source": name, **source_kwargs,
    "weight", "caption", "loss_weight", "catalog", "import_to"}`. Each field:
    docs/concepts/data.md."""

    datasets: list[dict] = field(default_factory=list)
    resolution_mode: str = "resize"
    target_area: int = 1024 * 1024
    size_step: int = 16
    aspect_range: tuple[float, float] = (0.25, 4.0)
    upscale: str = "never"
    crop: str = "center"
    batching: str = "tokens"
    max_tokens: int = 16384
    max_samples: int = 0
    token_budget: str = "estimate"
    overlong: str = "drop"
    batch_size: int = 4
    planner_kwargs: dict = field(default_factory=dict)
    caption: dict = field(default_factory=lambda: {"template": "tags"})
    caption_variants: int = 4
    text_drop: float = 0.1
    latent_cache: str = "offline"
    text_cache: str = "offline"
    cache_dtype: str = "bf16"
    cache_dir: str = ""
    latent_encoder_id: str = "flux2-vae"
    latent_encoder_spec: str = ""
    latent_draw: str = "mode"
    text_encoder_id: str = "qwen3.5-9b"
    text_encoder_spec: str = ""
    latent_factor: int = LATENT_FACTOR
    flip: bool = False
    background: str | tuple[int, int, int] = "white"
    resample: str = "lanczos"
    text_chars_per_token: float = 3.5
    text_overhead_tokens: int = 12
    max_text_tokens: int = 4096
    num_workers: int = 4
    prefetch: int = 2
    pin_memory: bool = True
    seed: int = 0
    data_rescan: bool | str = False
    data_scan_workers: int = 8
    data_wait: float = 3600.0
    data_balance: bool = False
    grad_acc: int = 1
    edit_training: bool = False
    masked_training: bool = False
    mask_floor: float = 0.1
    mask_prior_weight: float = 0.0
    dop_enabled: bool = False
    dop_trigger: str = ''
    dop_class: str = ''
    dop_every: int = 1
    element_boost: bool = False
    element_boost_area: str = 'head'
    element_boost_weight: float = 9.0
    element_boost_steps_per_epoch: int = 0
    element_boost_detector_python: str = ''
    caption_priority_schedule: list = field(default_factory=list)
    caption_priority_trigger: str = ''

    @classmethod
    def from_knobs(cls, knobs: dict) -> "DataConfig":
        """Pick this config's fields from a dict of UPPER_CASE train-script globals;
        `cache_dir` is resolved with `resolved_cache_dir`."""
        names = cls.__dataclass_fields__
        cfg = cls(**{k.lower(): v for k, v in knobs.items() if k.lower() in names})
        cfg.cache_dir = resolved_cache_dir(cfg)
        return cfg


def encoder_key_id(encoder_id: str, spec: str) -> str:
    """The encoder identity a cache key hashes: the encoder id, plus its compute spec
    (`latent_encoder_spec` / `text_encoder_spec`) when one is set."""
    return f"{encoder_id}/{spec}" if spec else encoder_id


def resolved_cache_dir(cfg: DataConfig) -> str:
    """`cache_dir` when set; "" when both caches are off or no dataset has a path; else
    `<path>/cache` of the first dataset with a `path` (its folder when it is a file)."""
    if cfg.cache_dir:
        return cfg.cache_dir
    if cfg.latent_cache == "off" and cfg.text_cache == "off":
        return ""
    return _default_cache_dir(cfg)


def catalog_cache_dir(cfg: DataConfig) -> str:
    """Where the catalog files live: the resolved cache dir, or the dir it would be
    with the tensor caches off ("" when no dataset has a path)."""
    return cfg.cache_dir or _default_cache_dir(cfg)


def _default_cache_dir(cfg: DataConfig) -> str:
    paths = [str(entry["path"]) for entry in cfg.datasets if entry.get("path")]
    if not paths:
        return ""
    path = paths[0]
    is_file = "*" in path or os.path.isfile(path) or bool(os.path.splitext(path)[1])
    root = os.path.dirname(os.path.abspath(path)) if is_file else path
    return os.path.join(root, "cache")


def type_problems(cfg: DataConfig) -> list[str]:
    """One line per field whose value does not have its annotated type
    (`kohakumoss_common.typecheck.matches`: a float field takes an int)."""
    return [
        f"{name.upper()}={value!r} is not {describe(annotation)}"
        for name, value, annotation in mismatches(cfg)
    ]


def data_problems(cfg: DataConfig) -> list[str]:
    """Every knob combination that would make `MossDataset(cfg)` (or its first batch)
    fail; empty when the config builds. A field of the wrong type is reported alone
    (`type_problems`), ahead of the checks that read its value."""
    problems = type_problems(cfg)
    if problems:
        return problems
    for name, value, allowed in (
        ("RESOLUTION_MODE", cfg.resolution_mode, PLANNERS.names()),
        ("BATCHING", cfg.batching, sorted(BATCHINGS)),
        ("OVERLONG", cfg.overlong, sorted(OVERLONG)),
        ("LATENT_CACHE", cfg.latent_cache, list(MODES)),
        ("TEXT_CACHE", cfg.text_cache, list(MODES)),
        ("CACHE_DTYPE", cfg.cache_dtype, sorted(STORAGE)),
        ("TOKEN_BUDGET", cfg.token_budget, list(TOKEN_BUDGETS)),
        ("DATA_RESCAN", cfg.data_rescan, list(RESCAN)),
        ("UPSCALE", cfg.upscale, ["never", "to_area"]),
        ("CROP", cfg.crop, ["center", "random"]),
        ("LATENT_DRAW", cfg.latent_draw, ["mode", "sample"]),
        ("RESAMPLE", cfg.resample, sorted(RESAMPLE)),
    ):
        if value not in allowed:
            problems.append(f"{name}={value!r} is not one of {allowed}")
    if isinstance(cfg.background, str) and cfg.background not in BACKGROUNDS:
        problems.append(
            f"BACKGROUND={cfg.background!r} is not one of {sorted(BACKGROUNDS)}"
        )
    if not cfg.datasets:
        problems.append("DATASETS is empty")
    if not 0 <= cfg.mask_floor <= 1:
        problems.append('MASK_FLOOR must be between 0 and 1')
    if cfg.element_boost and cfg.element_boost_area not in ('face', 'head', 'person', 'no_clothes', 'body_clothes', 'body', 'clothes', 'not_faces', 'background'):
        problems.append('ELEMENT_BOOST_AREA is not a supported region')
    if not 0 <= cfg.mask_prior_weight < float('inf'):
        problems.append('MASK_PRIOR_WEIGHT must be finite and nonnegative')
    if cfg.mask_prior_weight > 0 and not cfg.masked_training:
        problems.append('MASK_PRIOR_WEIGHT requires MASKED_TRAINING')
    if cfg.dop_enabled:
        from kohakumoss_data.dop import pairs_of
        try:
            pairs_of(cfg.dop_trigger, cfg.dop_class)
        except ValueError as exc:
            problems.append(str(exc))
        if cfg.dop_every < 1:
            problems.append('DOP_EVERY must be a positive integer')
    if cfg.element_boost and (cfg.element_boost_steps_per_epoch < 1 or not cfg.element_boost_detector_python):
        problems.append('ELEMENT_BOOST needs ELEMENT_BOOST_STEPS_PER_EPOCH and ELEMENT_BOOST_DETECTOR_PYTHON')
    if cfg.element_boost and (not 0 < cfg.element_boost_weight < float('inf')):
        problems.append('ELEMENT_BOOST_WEIGHT must be positive and finite')
    if cfg.element_boost and cfg.element_boost_detector_python and not os.path.isfile(cfg.element_boost_detector_python):
        problems.append('ELEMENT_BOOST_DETECTOR_PYTHON must point to an existing interpreter')
    if cfg.masked_training or cfg.element_boost:
        if any(entry.get('source') not in ('folder', 'kohya', 'edit_pairs') for entry in cfg.datasets):
            problems.append('MASKED_TRAINING and ELEMENT_BOOST currently need folder, kohya, or edit_pairs sources')
    caches_on = cfg.latent_cache != "off" or cfg.text_cache != "off"
    if caches_on and not resolved_cache_dir(cfg):
        problems.append(
            "a cache is not 'off' but CACHE_DIR is empty and no dataset has a path: "
            "set CACHE_DIR"
        )
    if cfg.token_budget == "exact" and cfg.text_cache != "offline":
        problems.append("TOKEN_BUDGET='exact' needs TEXT_CACHE='offline'")
    random_crop = cfg.crop == "random" or cfg.resolution_mode == "shifted_square"
    if cfg.latent_cache == "offline" and random_crop:
        problems.append(
            "LATENT_CACHE='offline' needs a centre crop (CROP='center', not "
            "RESOLUTION_MODE='shifted_square')"
        )
    if cfg.size_step % cfg.latent_factor:
        problems.append(
            f"SIZE_STEP must be a multiple of the latent factor ({cfg.latent_factor})"
        )
    if cfg.max_tokens < 2:
        problems.append("MAX_TOKENS must be >= 2")
    return problems + entry_problems(cfg)


def entry_problems(cfg: DataConfig) -> list[str]:
    """Per dataset entry: its source's own checks (`problems(entry)`), and a caption
    template that reads the row geometry (`geometric`) under a crop or flip it cannot
    follow (a random crop, a flip)."""
    out = []
    random_crop = cfg.crop == "random" or cfg.resolution_mode == "shifted_square"
    for entry in cfg.datasets:
        name = entry.get("source")
        source = SOURCES.get(name) if name in SOURCES else None
        if source is not None and hasattr(source, "problems"):
            out += source.problems(entry)
        caption = entry.get("caption", cfg.caption) or {}
        kind = caption.get("template", "tags") if isinstance(caption, dict) else caption
        template = CAPTIONS.get(kind) if kind in CAPTIONS else None
        if getattr(template, "geometric", False) and (random_crop or cfg.flip):
            out.append(
                f"caption template {kind!r} follows the row's centre crop: needs "
                "CROP='center', FLIP=False and not RESOLUTION_MODE='shifted_square'"
            )
    return out


def pipeline_problems(cfg: DataConfig) -> list[str]:
    """What keeps every planned batch from fitting a static (max_tokens, max_samples)
    pipeline micro-batch shape; empty when it always fits."""
    problems = []
    if cfg.batching == "count":
        problems.append("pipeline needs BATCHING='tokens' or 'tokens_ffd', not 'count'")
    if cfg.max_samples < 1:
        problems.append(
            "pipeline needs MAX_SAMPLES >= 1 (the micro-batch sample slots)"
        )
    if cfg.token_budget != "exact":
        problems.append(
            "pipeline needs TOKEN_BUDGET='exact' (text lengths from the cache)"
        )
    if cfg.text_cache != "offline":
        problems.append("pipeline needs TEXT_CACHE='offline' (the exact text lengths)")
    return problems
