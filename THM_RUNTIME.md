# THM KohakuMossTrainer

This fork is the trainer runtime used by [THM Kohaku Toolkit](https://github.com/TripleHeadedMonkey/THM-Kohaku-Toolkit). It is based on KohakuBlueleaf's KohakuMossTrainer, commit 78416a26f947ea075feb1c4d48db5f069d515c02. The upstream KohakuMoss license and notices are retained.

Native additions include caption priority and scheduled resolutions, optional training-mask and preservation behavior, training and preview controls, and Automagic3 support. The toolkit interface remains a separate project. Optional third-party preprocessors require user-supplied local paths. The default install does not fetch their weights. For optional FizGig detection, install FizGig separately or set FIZGIG_SOURCE_DIR to its source directory in the detector's environment. Kandinsky paths may be set in the training config; none are supplied by default.

Keep dependencies of standalone features in native modules and expose the settings in scripts/train/moss.py. The upstream CLI and configs remain available. Some Toolkit compatibility hooks still live in the separate Toolkit and are not included in the native feature claim.
