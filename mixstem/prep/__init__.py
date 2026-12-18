"""Prep: master + Serato-annotate a rendered edit, natively (no shell-out).

Ports ReadySet's PN-Match master + Serato Markers2 cue-writing into MixStem's own
environment so Gig mode runs the whole pipeline in one process, on Windows and Mac —
using only cross-platform Python deps (numpy / scipy / librosa / soundfile / pyloudnorm /
mutagen / serato-tools). MixStem supplies the beatgrid and the block-boundary cues, so the
madmom-based re-detection ReadySet used is gone entirely.
"""
from .master import master_and_cue

__all__ = ["master_and_cue"]
