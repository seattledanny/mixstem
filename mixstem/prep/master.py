"""master_and_cue — the native replacement for the ReadySet shell-out.

One call: PN-Match master a rendered edit, then write Serato Markers2 hot cues (from
MixStem's block boundaries) + BPM-lock + TBPM. Runs in-process on Windows and Mac.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any, Optional, Sequence

log = logging.getLogger("mixstem.prep")


def master_and_cue(
    in_path: Path | str,
    out_path: Path | str,
    *,
    bpm: Optional[float] = None,
    cue_points: Optional[Sequence[dict]] = None,
    bar_times: Optional[Sequence[float]] = None,
    bpmlock: bool = True,
    key: Optional[str] = None,
) -> dict[str, Any]:
    """PN-Match master ``in_path`` → ``out_path``, then annotate for Serato.

    Args:
        in_path: The rendered edit (mp3) to master.
        out_path: Where the mastered, cued file is written.
        bpm: The grid BPM MixStem built the edit at (→ TBPM + the locked grid).
        cue_points: ``[{"t": seconds, "label": str}, ...]`` block boundaries → hot cues.
        bar_times: Optional bar-line times to snap cues onto (belt-and-braces).
        bpmlock: Lock the grid so Serato trusts MixStem's BPM (recommended for edits).
        key: Optional Camelot/key string for TKEY (MixStem does not estimate one).

    Returns:
        A summary: mastering LUFS deltas, cues written, and the read-back verification.
    """
    from ..audio import pn_master
    from . import serato_annotate as sa

    in_path = Path(in_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── 1. PN-Match master (writes out_path) ──────────────────────────────────
    master = pn_master.process_track(in_path, out_path)
    if master.get("skipped"):
        # Below the loudness floor to master safely — keep the edit as-is so the cues still
        # land on a real file (a quiet interlude shouldn't cost the DJ their cue points).
        if not out_path.exists():
            shutil.copy2(str(in_path), str(out_path))
        log.info("PN master skipped (%s); cueing the unmastered edit", master.get("reason"))

    # ── 2. Serato Markers2 cues + BPM-lock ────────────────────────────────────
    placement = {"cues": sa.cues_from_points(cue_points or [], bar_times)}
    markers = sa.write_markers2_geob(out_path, placement, bpmlock=bpmlock)

    # ── 3. ID3 basics (TBPM / TKEY / COMM) ────────────────────────────────────
    id3 = sa.write_id3_basics(out_path, bpm=bpm, key=key)

    verify = sa.verify_written(out_path)
    return {
        "output": str(out_path),
        "master": master,
        "markers2": markers,
        "id3": id3,
        "verify": verify,
        "n_cues_placed": verify.get("n_cues", 0),
    }
