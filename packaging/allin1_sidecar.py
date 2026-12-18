#!/usr/bin/env python3
"""allin1 section-detection sidecar — the cross-interpreter boundary for MixStem.

WHY this file lives OUTSIDE the MixStem package and is run by a DIFFERENT interpreter
--------------------------------------------------------------------------------------
allin1's dependency stack is vintage-locked and cannot share MixStem's interpreter:
MixStem's frozen backend is Python 3.13 + torch 2.13, while allin1 requires Python 3.11 +
torch 2.2.2 + natten 0.14.6 + madmom + numpy<2 (see the bake-off note "The catch — the
allin1 dependency stack"). The two cannot be `pip install`-ed into one venv. So allin1
runs as its own isolated process, driven over a JSON boundary, exactly as the proto's
``run_allin1.py`` already does.

This script MUST be executed by the allin1 proto venv's python, NEVER by MixStem's::

    ~/groovix-allin1-proto/.venv/bin/python packaging/allin1_sidecar.py \
        --audio "<track>.mp3" [--demix-dir <dir>] [--spec-dir <dir>] [--out <json>]

Output (to ``--out`` or stdout) is a single JSON object::

    {"bpm": 86, "downbeats": [...], "segments": [{"label", "start", "end"}, ...]}

MixStem keeps its OWN beatgrid: it discards allin1's ``bpm``/``downbeats`` for bar/tempo
authority (they are emitted here only as a fallback signal). Only ``segments`` — the
section boundaries and functional labels — are load-bearing.

Demix reuse (avoids double separation)
--------------------------------------
allin1 runs HTDemucs internally and writes/reads it at
``<demix_dir>/htdemucs/<track-stem>/{drums,bass,other,vocals}.wav``. It SKIPS any track
already demixed there ("Found N tracks already demixed"). Point ``--demix-dir`` at a
directory already holding MixStem's 4 htdemucs stems in that layout and allin1 does zero
separation. When the demix is absent, allin1 self-separates into ``--demix-dir`` (slow the
first time, then cached for subsequent runs).
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

_CORE_STEMS = ("drums", "bass", "other", "vocals")


def _demix_is_present(audio: str, demix_dir: str) -> bool:
    """True when the 4 htdemucs stems for ``audio`` already sit in ``demix_dir``.

    Mirrors ``allin1.demix``'s own reuse check: ``<demix_dir>/htdemucs/<stem>/{name}.wav``.
    When present, allin1 skips separation entirely.
    """
    out = Path(demix_dir) / "htdemucs" / Path(audio).stem
    return out.is_dir() and all((out / f"{n}.wav").is_file() for n in _CORE_STEMS)


def _ensure_demix(audio: str, demix_dir: str, device: str = "cpu") -> None:
    """Separate ``audio`` into ``demix_dir`` IN-PROCESS when the demix is absent.

    WHY this exists: allin1's own ``demix`` self-separates by spawning
    ``[sys.executable, '-m', 'demucs.separate', …]``. That works when ``sys.executable`` is a
    real Python, but in a PyInstaller-FROZEN sidecar ``sys.executable`` is the bundle
    executable, which does not accept ``-m demucs.separate`` — so allin1's self-separation
    is broken in the frozen build. This runs Demucs in-process instead, and deliberately
    avoids Demucs's ffmpeg-based ``AudioFile`` loader: the audio is read with ``soundfile``
    (libsndfile decodes mp3/wav/… directly) and fed to ``Separator.separate_tensor``, so the
    whole path is ffmpeg-free and works under a stripped PATH. Stems are written with
    ``soundfile`` in the exact layout allin1 reuses, so allin1 then does zero separation.

    Best-effort: on any failure it returns quietly, leaving allin1 to attempt its own demix
    (which still works in the dev proto venv). Never raises.
    """
    if _demix_is_present(audio, demix_dir):
        return
    try:
        import numpy as np  # noqa: F401  (soundfile returns ndarray)
        import soundfile as sf
        import torch
        from demucs.api import Separator

        data, sr = sf.read(str(audio), dtype="float32", always_2d=True)  # (samples, channels)
        wav = torch.from_numpy(data.T).contiguous()  # Demucs wants (channels, samples)
        if wav.shape[0] == 1:  # mono → fake-stereo, htdemucs expects 2 channels
            wav = wav.repeat(2, 1)
        separator = Separator(model="htdemucs", device=device, progress=True)
        # separate_tensor resamples to the model rate internally and returns stems at it.
        _origin, stems = separator.separate_tensor(wav, sr)
        out = Path(demix_dir) / "htdemucs" / Path(audio).stem
        out.mkdir(parents=True, exist_ok=True)
        model_sr = int(separator.samplerate)
        for name, tensor in stems.items():
            arr = tensor.detach().cpu().numpy().T  # (samples, channels)
            sf.write(str(out / f"{name}.wav"), arr, model_sr, subtype="FLOAT", format="WAV")
        print(
            f"[allin1_sidecar] in-process demix complete for {Path(audio).name} "
            f"-> {out}",
            file=sys.stderr,
        )
    except Exception as exc:  # noqa: BLE001 — fall through to allin1's own demix
        print(
            f"[allin1_sidecar] in-process demix skipped ({type(exc).__name__}: {exc}); "
            "allin1 will attempt its own separation",
            file=sys.stderr,
        )


def _run(audio: str, demix_dir: str | None, spec_dir: str | None) -> dict:
    import allin1  # imported lazily so --help works without the heavy stack

    kwargs: dict = dict(
        device="cpu",
        keep_byproducts=True,
        overwrite=True,  # re-run the analysis transformer; the demix itself is still reused
        multiprocess=False,
    )
    if demix_dir:
        Path(demix_dir).mkdir(parents=True, exist_ok=True)
        kwargs["demix_dir"] = demix_dir
        # Seed the demix in-process so allin1 never spawns `python -m demucs.separate`
        # (broken in a frozen bundle). No-op when MixStem already populated the demix.
        _ensure_demix(audio, demix_dir, device="cpu")
    if spec_dir:
        Path(spec_dir).mkdir(parents=True, exist_ok=True)
        kwargs["spec_dir"] = spec_dir

    res = allin1.analyze(audio, **kwargs)

    segments = [
        {
            "label": str(s.label),
            "start": round(float(s.start), 4),
            "end": round(float(s.end), 4),
        }
        for s in res.segments
    ]
    return {
        "bpm": res.bpm,
        "downbeats": [round(float(x), 4) for x in list(res.downbeats)],
        "segments": segments,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="allin1 section-detection sidecar for MixStem")
    parser.add_argument("--audio", required=True, help="path to the source audio file")
    parser.add_argument(
        "--demix-dir",
        default=None,
        help="HTDemucs demix root; pre-populate <dir>/htdemucs/<stem>/ to skip separation",
    )
    parser.add_argument("--spec-dir", default=None, help="allin1 spectrogram cache dir")
    parser.add_argument(
        "--out",
        default=None,
        help="write JSON here; if omitted the JSON is printed to stdout",
    )
    args = parser.parse_args(argv)

    audio = str(Path(args.audio).expanduser())
    if not Path(audio).is_file():
        print(json.dumps({"error": f"audio not found: {audio}"}), file=sys.stderr)
        return 2

    try:
        payload = _run(audio, args.demix_dir, args.spec_dir)
    except Exception as exc:  # noqa: BLE001 — the boundary must report, not crash MixStem
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        traceback.print_exc()
        return 1

    text = json.dumps(payload)
    if args.out:
        Path(args.out).expanduser().write_text(text, encoding="utf-8")
        # Also emit a one-line summary to stderr so a human run shows progress.
        print(
            f"[allin1_sidecar] {len(payload['segments'])} segments, bpm={payload['bpm']} "
            f"-> {args.out}",
            file=sys.stderr,
        )
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    # A PyInstaller-frozen program re-executes itself to spawn multiprocessing children;
    # without this, such a child re-runs main(), trips argparse ("--audio required"), and
    # prints a spurious error. freeze_support() makes the child hand off to the worker
    # entry instead. Harmless (a no-op) when run from a normal interpreter.
    import multiprocessing

    multiprocessing.freeze_support()
    raise SystemExit(main())
