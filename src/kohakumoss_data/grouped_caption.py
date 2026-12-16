"""Grouped captions: sequential views over a single planned source."""
from dataclasses import replace

from kohakumoss_data.dataset import MossDataset
from kohakumoss.training.caption_priority import variants
from kohakumoss.training.grouped_caption_plan import parse_views


class GroupedPlanner:
    def __init__(self, primary, views):
        self.primary = primary
        self.views = views

    def __getattr__(self, name):
        if name == "primary":
            raise AttributeError(name)
        return getattr(self.primary, name)

    def plan(self, index, rank, world):
        if index < 0 or rank != 0 or world != 1:
            raise ValueError("Grouped views require one training rank and nonnegative index")
        update, slot = divmod(index, len(self.views))
        plan = self.primary.plan(update, rank, world)
        if len(plan.items) != 1:
            raise ValueError("Grouped views require exactly one source image")
        anchor = plan.items[0]
        if anchor.img_keep or anchor.text_limit:
            raise ValueError("Grouped views do not support truncated samples")
        side = self.views[slot].resolution
        item = replace(anchor, target_hw=(side, side))
        return replace(plan, index=index, items=[item], token_budget=self.primary.tokens(item))

    def epoch_length(self, e=0):
        return len(self.views) * self.primary.epoch_length(e)


class GroupedMossDataset(MossDataset):
    def __init__(self, cfg, spec, *, writer=True):
        views = parse_views(spec, cfg.size_step)
        if (not views or cfg.resolution_mode != "square_crop"
                or cfg.target_area != views[-1].resolution ** 2 or cfg.batching != "count"
                or cfg.batch_size != 1 or cfg.grad_acc != len(views) or cfg.data_balance
                or cfg.caption_variants != 1 or cfg.text_drop or cfg.edit_training
                or cfg.masked_training or cfg.dop_enabled or cfg.element_boost
                or cfg.caption_priority_schedule or cfg.latent_cache != "off"
                or cfg.text_cache != "off"):
            raise ValueError("Grouped captions require square crop, batch one, one accumulation per view, no caches/dropout or other caption modes")
        super().__init__(cfg, writer=writer)
        self.views = views
        self.planner = GroupedPlanner(self.planner, views)

    def occurrence_caption(self, row_id, variant, index, rank):
        view = self.views[index % len(self.views)]
        raw = self.catalog[row_id].caption_nl
        if not raw:
            raise ValueError("Grouped views require structured Prompt Poker captions")
        name = "full" if view.caption == "original" else view.caption
        caption = variants(raw, profile="subject_first_v1")[name]
        if not caption.strip():
            raise ValueError(f"Missing {view.caption} branch for {view.resolution}px view")
        if len(caption) > self.cfg.max_text_tokens * self.cfg.text_chars_per_token:
            raise ValueError(f"Grouped caption exceeds the configured text budget: {view.caption}")
        return caption
