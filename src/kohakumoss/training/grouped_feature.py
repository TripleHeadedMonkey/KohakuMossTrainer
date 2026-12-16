
from kohakumoss.training.grouped_caption_plan import parse_views


def problems(k):
    try:
        views = parse_views(k.get("GROUPED_CAPTION_VIEWS"), k.get("SIZE_STEP", 16))
    except (ValueError, TypeError) as exc:
        return [str(exc)]
    opt_in = k.get("ALLOW_GROUPED_CAPTION_REASSIGN", False)
    if type(opt_in) is not bool or (opt_in and not views):
        return ["Caption reassignment needs an enabled grouped-caption profile and a boolean opt-in"]
    if not views:
        return []
    issues = []
    if (len(views) != 3 or k.get("TARGET_AREA") != views[-1].resolution ** 2
            or k.get("GRAD_ACC") != 3 or k.get("BATCH_SIZE") != 1
            or k.get("RESOLUTION_MODE") != "square_crop" or k.get("BATCHING") != "count"
            or k.get("NUM_WORKERS") != 0 or k.get("CAPTION_VARIANTS") != 1
            or k.get("TEXT_DROP") or k.get("LATENT_CACHE") != "off" or k.get("TEXT_CACHE") != "off"):
        issues.append("Grouped captions need three views, target resolution as the largest, square crop, batch one, GRAD_ACC=3, zero workers and no dropout/caches")
    if (k.get("VARIANT") != "base" or k.get("ALGO") != "lora" or k.get("OPTIMIZER") != "adamw"
            or k.get("LOSS") != "mse" or k.get("PRECISION") != "bf16"
            or k.get("DRIVER") != "native" or k.get("PARALLEL") != "none"
            or len(k.get("DEVICES") or ()) != 1 or any(k.get(name) for name in (
                "ENCODE_DEVICES", "DATA_BALANCE", "PLANNER_KWARGS", "RESOLUTION_SCHEDULE",
                "CAPTION_PRIORITY_SCHEDULE", "EDIT_TRAINING", "MASKED_TRAINING", "DOP_ENABLED",
                "SDA_ENABLED", "POSITIVE_CONTRAST_ENABLED", "POSITIVE_CONTRAST_SCHEDULE",
                "KANDINSKY_UPSCALE", "TRAIN_QWEN_TEXT", "TEACHER", "ELEMENT_BOOST",
                "BLANK_PRESERVE_WEIGHT", "MASK_PRIOR_WEIGHT", "STATIC_NOISE_FILE"))):
        issues.append("Grouped captions currently require single-GPU Base LoRA, BF16 MSE and AdamW without auxiliary objectives")
    return issues


def build_loader(cfg, spec, rank, world, transform):
    from kohakumoss_data.loader import Loader
    from kohakumoss_data.grouped_caption import GroupedMossDataset
    dataset = GroupedMossDataset(cfg, spec)
    return Loader(dataset, rank=rank, world=world, num_workers=0, prefetch=cfg.prefetch,
                  pin_memory=cfg.pin_memory, transform=transform)
