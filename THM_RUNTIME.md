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
