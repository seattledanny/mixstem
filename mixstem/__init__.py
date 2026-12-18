"""MixStem — the DJ Edit Factory.

Takes a 3-4 minute radio edit and produces a 6-8 minute extended mix with a long
drums-only intro and outro, so a DJ can beat-mix in and out of it.

The architectural premise, and the thing that makes the result seamless: **the intro and
outro are built from the record's own stems** — separated with Demucs, then looped and
layered — never generated from scratch. Because every generated bar is made of the same
audio as the record, it matches key, swing, drum timbre and mix bus by construction.

Package layout::

    mixstem.contracts    shared dataclasses + Protocols — read this first
    mixstem.config       paths, drive resolution, user settings
    mixstem.db           mixstem.db (ours, read-write) + library.db (TagDeck's, read-only)
    mixstem.audio        decode, analysis, separation, loop finding, rendering
    mixstem.arrangement  templates, the plan model, the builder
    mixstem.web          Flask app + the job runner behind pywebview

Part of the Groovix suite. Brand accent: coral ``#ff7a8c`` (``--accent-mixstem``).
"""

__version__ = "0.1.0"
__product__ = "MixStem"

__all__ = ["__version__", "__product__"]
