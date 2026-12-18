# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec — freeze the allin1 section-detection sidecar into a standalone bundle.

Phase A of the Groovix MixStem dual-platform migration: make allin1 self-contained on
macOS so the shipped MixStem .app carries its own allin1 sidecar and the DJ never installs
Python 3.11 / torch 2.2.2 / natten / madmom by hand.

WHY a SEPARATE bundle from mixstem-backend.spec
------------------------------------------------
allin1's stack is interpreter-locked to Python 3.11 + torch 2.2.2 + natten 0.14.6 + madmom
+ numpy<2, which cannot coexist with MixStem's own frozen backend (3.13 + torch 2.13).
So MixStem ships TWO onedir bundles and talks to this one over the JSON sidecar boundary
(:mod:`mixstem.audio.allin1_sections`). This spec is built FROM the allin1 proto venv:

    ~/groovix-allin1-proto/.venv/bin/python -m PyInstaller \
        packaging/allin1-sidecar.spec --noconfirm --distpath dist --workpath build

Produces ``dist/allin1-sidecar/allin1-sidecar`` — invoked exactly like the dev command,
minus the interpreter+script split (the script is embedded):

    dist/allin1-sidecar/allin1-sidecar --audio "<track>.mp3" \
        [--demix-dir <dir>] [--spec-dir <dir>] [--out <json>]

Onedir (NOT onefile): onefile re-unpacks torch + the model graph on every launch; onedir
pays that once at build time. Model weights are NOT bundled — allin1's Harmonix weights and
HTDemucs weights download to the torch-hub cache on first run (the sidecar's in-process
demix uses ``demucs.api`` and libsndfile, so it needs no ffmpeg on PATH).
"""

from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

# SPECPATH points at packaging/; the repo root is its parent and holds the sidecar script.
REPO_ROOT = Path(SPECPATH).resolve().parent  # noqa: F821 - PyInstaller global
ENTRY = str(REPO_ROOT / "packaging" / "allin1_sidecar.py")

datas = []
binaries = []
hiddenimports = []


def _merge(collected):
    d, b, h = collected
    datas.extend(d)
    binaries.extend(b)
    hiddenimports.extend(h)


def _try_all(name):
    """collect_all a package, tolerating one that is not installed (optional extras)."""
    try:
        _merge(collect_all(name))
    except Exception as exc:  # noqa: BLE001 - a missing optional extra is fine
        print(f"[allin1-sidecar.spec] collect_all({name!r}) skipped: {exc}")


# ── The deep-learning + audio stack ──────────────────────────────────────────
# torch: hidden imports + the libtorch dylibs natten and demucs link against.
_try_all("torch")

# allin1 itself: package code + its bundled config data. Pulls the analyze/demix/
# spectrogram/model modules the JSON path walks.
_try_all("allin1")

# natten (neighborhood attention): ships a compiled _C.cpython-311-darwin.so that links
# libtorch. collect_all grabs the package; collect_dynamic_libs makes the .so a bundled
# binary so it is not missed by the module-graph scan.
_try_all("natten")
binaries += collect_dynamic_libs("natten")

# madmom: Cython extension modules (.so) + its audio/data files. Used for the STFT
# spectrogram chain in allin1.spectrogram.
_try_all("madmom")
hiddenimports += collect_submodules("madmom")

# demucs: the sidecar separates in-process via demucs.api when the demix is absent.
_try_all("demucs")
hiddenimports += collect_submodules("demucs")

# librosa + its lazy submodules and data registry; numba/llvmlite JIT it leans on.
_try_all("librosa")
_try_all("numba")
_try_all("llvmlite")
_try_all("pooch")
_try_all("resampy")

# soundfile: libsndfile dylib rides along (decodes mp3/wav without ffmpeg).
_try_all("soundfile")
datas += collect_data_files("soundfile")

# scientific base.
_try_all("scipy")
_try_all("sklearn")

# allin1 config uses hydra + omegaconf (+ antlr runtime); its __init__ imports matplotlib
# via visualize.py, so matplotlib must import cleanly even though we never plot.
_try_all("hydra")
_try_all("omegaconf")
_try_all("matplotlib")

# demucs helpers + misc that are imported lazily / by string.
for _opt in ("julius", "lameenc", "einops", "antlr4", "tqdm"):
    _try_all(_opt)


# ── Hidden imports the static graph misses ───────────────────────────────────
hiddenimports += [
    "sklearn.utils._typedefs",
    "sklearn.neighbors._partition_nodes",
    "scipy.linalg",
    "scipy.ndimage",
    "scipy.sparse.csgraph",
    "scipy.special.cython_special",
    "scipy.io.wavfile",
    # hydra discovers these plugins by import string.
    "hydra._internal.core_plugins.basic_launcher",
    "hydra._internal.core_plugins.basic_sweeper",
    # numba internals occasionally missed.
    "numba.core.typing.cffi_utils",
]

hiddenimports = sorted(set(hiddenimports))

# Keep the bundle lean + avoid a Tk/GUI dependency: matplotlib runs headless (Agg), and
# the training-only demucs extras are guarded by try/except in demucs.
excludes = [
    "tkinter",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "IPython",
    "notebook",
    "pytest",
]


block_cipher = None

a = Analysis(  # noqa: F821 - PyInstaller global
    [ENTRY],
    pathex=[str(REPO_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
    cipher=block_cipher,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="allin1-sidecar",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,  # headless: stdout carries the JSON payload, stderr the progress log.
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,  # native (arm64 on this Apple Silicon host)
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="allin1-sidecar",
)
