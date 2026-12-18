"""Audio layer — everything that touches samples.

Modules:

* :mod:`mixstem.audio.io` — decode, resample, write. The only place ffmpeg and soundfile
  are called.
* :mod:`mixstem.audio.analysis` — beatgrid + section map (:class:`~mixstem.contracts.Analyzer`).
* :mod:`mixstem.audio.stems` — Demucs separation (:class:`~mixstem.contracts.StemSeparator`).
* :mod:`mixstem.audio.loops` — drum-cycle scoring (:class:`~mixstem.contracts.LoopFinder`).
* :mod:`mixstem.audio.render` — splice, crossfade, normalise, write (:class:`~mixstem.contracts.Renderer`).

Rules for everything in this package:

1. **Defensive on every path.** Malformed files, zero-length sections and missing stems
   are expected inputs, not exceptional ones. Degrade with a
   :class:`~mixstem.contracts.AnalysisWarning`; raise only for genuine I/O failure.
2. **Bars are the unit.** Sample offsets are derived from the beatgrid at the last
   possible moment so rounding error never accumulates across an arrangement.
3. **Never import from :mod:`mixstem.web`.** The audio layer must be usable headless.

Heavy dependencies (torch, demucs, librosa, soundfile) are imported inside the submodules,
not here, so ``import mixstem.audio`` stays cheap.
"""

__all__: list[str] = []
