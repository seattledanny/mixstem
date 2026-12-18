"""Arrangement layer — turning an analysis into a plan.

Modules:

* :mod:`mixstem.arrangement.templates` — the built-in presets. "Wedding Extended" is the
  default: 16 bars drums intro, 8 bass build, 8 atmosphere, the original arrangement
  passed through, 16 breakdown (bridge x2), 16 instrumental tail, 32 drums outro with a
  fade over the last 8. Siblings: Club Extended (32/32 + drop repeats), Open Format
  (16/16, no breakdown), Intro Only (16/0).
* :mod:`mixstem.arrangement.model` — plan construction and validation helpers over
  :class:`~mixstem.contracts.ArrangementPlan`.
* :mod:`mixstem.arrangement.builder` — the :class:`~mixstem.contracts.ArrangementBuilder`
  implementation: template + analysis + TUNE overrides -> plan.

This package is pure data manipulation — no audio, no file I/O. That is what makes plans
serialisable into ``edits.plan_json`` and testable without any fixture audio.
"""

__all__: list[str] = []
