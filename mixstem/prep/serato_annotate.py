"""Serato Markers2 (hot cues, loops, BPM-lock) + ID3 BPM/key writing.

Ported from ReadySet's ``annotate_track.py`` (Holzhaus-format via serato-tools), adapted to
take MixStem's data directly: the beatgrid BPM and the arrangement's block-boundary cue
times. No madmom / essentia — MixStem already knows the grid and the cues exactly because it
built the edit. Pure ``mutagen`` + ``serato-tools``, so it runs on Windows and Mac.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

from mutagen.id3 import ID3, ID3NoHeaderError, TBPM, TKEY, COMM
from mutagen.mp3 import MP3
from serato_tools.track_cues_v2 import TrackCuesV2

# ── cue colour palette — slot → 3-byte RGB (Serato hot-cue defaults) ──────────
SLOT_RGB = {
    1: b"\xCC\x00\x00",  # red
    2: b"\xCC\x88\x00",  # orange
    3: b"\xCC\xCC\x00",  # yellow
    4: b"\x00\xCC\x00",  # green
    5: b"\x00\x00\xCC",  # blue
    6: b"\xCC\x00\xCC",  # pink/magenta
    7: b"\x00\xCC\xCC",  # cyan
    8: b"\xFF\xFF\xFF",  # white
}
TRACK_COLOR_DEFAULT = b"\x99\xFF\xFF"
COMM_DESC = "MixStem"
MAX_CUES = 8


def cues_from_points(cue_points: Sequence[dict], bar_times: Optional[Sequence[float]] = None) -> list[dict]:
    """Convert MixStem block-boundary cues → Serato placement cues.

    ``cue_points`` is ``[{"t": seconds, "label": str}, ...]`` in block order (cue 1 = bar 1,
    cue 2 = the hook, …). MixStem built the edit so the times are already on the grid; when
    ``bar_times`` is given each cue is snapped to the nearest bar line as a belt-and-braces
    alignment to the grid Serato will lock. Capped at 8 (Serato's hot-cue slots).
    """
    grid = sorted(float(b) for b in (bar_times or []))

    def snap(t: float) -> float:
        return min(grid, key=lambda d: abs(d - float(t))) if grid else float(t)

    out: list[dict] = []
    for i, cp in enumerate(cue_points or []):
        if i >= MAX_CUES:
            break
        t = cp.get("t")
        if t is None:
            continue
        out.append({
            "slot": i + 1,
            "position_s": max(0.0, snap(float(t))),
            "label": str(cp.get("label") or f"Cue {i + 1}"),
        })
    return out


def build_markers2_entries(placement: dict, bpmlock: bool = True) -> list:
    """TrackCuesV2 entries in Serato's canonical order: color · cues · loops · bpm-lock."""
    entries: list = [TrackCuesV2.ColorEntry(b"\x00", TRACK_COLOR_DEFAULT)]

    for cue in placement.get("cues") or []:
        if cue is None:
            continue
        slot = int(cue["slot"])
        position_ms = max(0, int(round(cue["position_s"] * 1000.0)))
        entries.append(
            TrackCuesV2.CueEntry(
                b"\x00", slot - 1, position_ms, b"\x00",
                SLOT_RGB.get(slot, SLOT_RGB[8]), b"\x00\x00",
                str(cue.get("label") or f"Cue {slot}"),
            )
        )

    # BPM-lock: MixStem built the edit at an exact constant tempo, so lock the grid rather
    # than let Serato re-detect (which mis-reads reconstructed/sparse-drum edits). Omitting
    # it lets Serato build its own grid; cues are absolute-time anchored either way.
    if bpmlock:
        entries.append(TrackCuesV2.BpmLockEntry(True))

    return entries


def write_markers2_geob(audio_path: Path, placement: dict, bpmlock: bool = True) -> dict:
    """Write the Serato Markers2 GEOB frame. Returns a small verification summary."""
    tags = TrackCuesV2(str(audio_path))
    tags.entries = build_markers2_entries(placement, bpmlock=bpmlock)
    tags._dump()
    tags.save(force=True)
    return {
        "cue_entries": sum(1 for e in tags.entries if isinstance(e, TrackCuesV2.CueEntry)),
        "bpmlock": any(isinstance(e, TrackCuesV2.BpmLockEntry) for e in tags.entries),
        "raw_data_bytes": len(tags.raw_data) if tags.raw_data else 0,
    }


def write_id3_basics(audio_path: Path, *, bpm: Optional[float], key: Optional[str] = None) -> dict:
    """Write TBPM (always, when known), TKEY (when a key is supplied), and a MixStem COMM.

    MixStem knows the exact grid BPM, so TBPM is authoritative. Key is optional — MixStem
    does not estimate it, so it is only written when a caller passes one.
    """
    try:
        id3 = ID3(str(audio_path))
    except ID3NoHeaderError:
        mp3 = MP3(str(audio_path))
        mp3.add_tags()
        mp3.save()
        id3 = ID3(str(audio_path))

    if bpm is not None:
        id3.setall("TBPM", [TBPM(encoding=3, text=[f"{float(bpm):.1f}"])])
    if key:
        id3.setall("TKEY", [TKEY(encoding=3, text=[str(key)])])

    comm_text = f"MixStem | bpm={float(bpm):.1f}" if bpm is not None else "MixStem"
    kept = [c for c in id3.getall("COMM") if getattr(c, "desc", "") != COMM_DESC]
    kept.append(COMM(encoding=3, lang="eng", desc=COMM_DESC, text=[comm_text]))
    id3.setall("COMM", kept)

    id3.save(str(audio_path))
    return {"TBPM": f"{float(bpm):.1f}" if bpm is not None else None, "TKEY": key or None}


def verify_written(audio_path: Path) -> dict:
    """Read the tags back — how the gig pipeline confirms cues actually landed."""
    id3 = ID3(str(audio_path))
    has_m2 = "GEOB:Serato Markers2" in id3
    entries: list[str] = []
    n_cues = 0
    if has_m2:
        try:
            tcv2 = TrackCuesV2(str(audio_path))
            entries = [type(e).__name__ for e in tcv2.entries]
            n_cues = sum(1 for e in tcv2.entries if isinstance(e, TrackCuesV2.CueEntry))
        except Exception as exc:  # noqa: BLE001
            entries = [f"<parse error: {exc}>"]
    tbpm = id3.get("TBPM")
    return {
        "markers2_present": has_m2,
        "n_cues": n_cues,
        "TBPM": tbpm.text[0] if tbpm else None,
        "entries": entries,
    }
