# THM KohakuMossTrainer

This fork is the trainer runtime used by [THM Kohaku Toolkit](https://github.com/TripleHeadedMonkey/THM-Kohaku-Toolkit). It is based on KohakuBlueleaf's KohakuMossTrainer, commit 78416a26f947ea075feb1c4d48db5f069d515c02. The upstream KohakuMoss license and notices are retained.

Native additions include caption priority and scheduled resolutions, optional training-mask and preservation behavior, training and preview controls, and Automagic3 support. The toolkit interface remains a separate project. Optional third-party preprocessors require user-supplied local paths. The default install does not fetch their weights. For optional FizGig detection, install FizGig separately or set FIZGIG_SOURCE_DIR to its source directory in the detector's environment. Kandinsky paths may be set in the training config; none are supplied by default.

Keep dependencies of standalone features in native modules and expose the settings in scripts/train/moss.py. The upstream CLI and configs remain available. Some Toolkit compatibility hooks still live in the separate Toolkit and are not included in the native feature claim.

## Run the fork without the Toolkit UI

Use the fork's Python environment, then generate a config for your GPU and dataset with `kohakumoss-config new train`. Keep your config outside the tracked source tree. To run the configuration locally:

```powershell
kogine run scripts/train/moss.py --config configs/user/my-run.py
```

Edit the native config rather than the web bridge for these settings:

| Native feature | Settings in the training script |
| --- | --- |
| Schedule the training resolution | `RESOLUTION_SCHEDULE`, for example `[(0, 512), (50, 768)]`. Entries are zero-based optimizer steps and target sizes. |
| Schedule positive conditioning contrast | [Fixed contrast keyframes](docs/guides/fixed-contrast-schedule.md) for the verified ordinary Base profile. |
| Choose caption priorities by phase | `CAPTION_PRIORITY_SCHEDULE`; set `CAPTION_PRIORITY_TRIGGER` when a trigger branch has positive weight. |
| Train using mask sidecars | `MASKED_TRAINING`, `MASK_FLOOR`, and optional `MASK_PRIOR_WEIGHT`. Sidecars are named `<image>-masklabel.png`. |
| Differential output preservation | `DOP_ENABLED`, `DOP_TRIGGER`, `DOP_CLASS`, `DOP_WEIGHT`, and `DOP_EVERY`. |
| Blank prompt preservation | `BLANK_PRESERVE_WEIGHT`; zero leaves it off. |
| Native Automagic3 | `OPTIMIZER = "automagic3"`; configure supported settings through `OPTIMIZER_KWARGS`. |
| Optional resolution pre-upscaling | `KANDINSKY_UPSCALE` and the optional external Python/model/weight paths. This is not required for ordinary training. |

Start with a small scratch dataset. Try an uninterrupted run and a stop/restart on the same config before trusting a new combination. Consult `scripts/train/moss.py` for the complete setting declarations; combining individually supported options does not prove they work together.

Useful browser-independent features should land as native settings and tests. Keep the queue, job-form migration, and web preview controls in the separate Toolkit. Toolkit-only adapters, including the scalar UIntX adapter and several stock loss/optimizer translators, should not be assumed to have matching standalone config flags until ported and validated here.

## Grouped multi-resolution captions

This opt-in Base LoRA feature processes three resolutions of the **same source crop**
sequentially, then makes one non-fused AdamW optimizer update. Each view contributes
one third of its mean loss rather than being weighted by its pixel count. Example:

```python
TARGET_AREA = 768**2
GROUPED_CAPTION_VIEWS = {"enabled": True, "views": [
    {"resolution": 384, "caption": "tags"},
    {"resolution": 576, "caption": "condensed"},
    {"resolution": 768, "caption": "original"},
]}
```

Use one GPU, native Base LoRA, BF16 MSE, batch size 1, gradient accumulation 3,
square crop, count batching, zero workers/dropout, and text/latent caching off.
The first supported profile does not combine this with separate caption priority
or resolution scheduling, auxiliary objectives, fused updates, or compilation.
The two smaller sizes must be distinct and below the job target. Input is a
structured Prompt Poker caption; the hybrid tag vocabulary is deliberately limited.

For a deliberate caption-only remap at checkpoint resume, set
`ALLOW_GROUPED_CAPTION_REASSIGN = True` and keep all three resolutions unchanged.
The checkpoint records the change and retains optimizer and loader state. Leaving
the feature off preserves existing training behavior.
