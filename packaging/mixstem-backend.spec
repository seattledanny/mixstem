# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec — freeze the MixStem Flask backend into a standalone sidecar.

Phase A, Step 2 of the Groovix MixStem dual-platform migration. Produces a
onedir bundle (``dist/mixstem-backend/``) that runs the same entry point as
``python run.py`` with no dev virtualenv on PATH:

    dist/mixstem-backend/mixstem-backend --web --port <PORT> --host 127.0.0.1

Onedir (NOT onefile) on purpose: onefile re-unpacks torch + demucs data on
every launch, adding seconds of cold-start; onedir pays that cost once at build
time. Name of the collected app / entry exe: ``mixstem-backend``.

Model weights are NOT bundled: htdemucs downloads to the torch hub cache on
first separation, matching the plan's "download on first run". This build only
needs to *import the whole audio stack* and serve the API.

Build from the repo root:

    .venv/bin/pyinstaller packaging/mixstem-backend.spec --noconfirm
"""

from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_submodules,
)

# ── Paths ────────────────────────────────────────────────────────────────────
# SPECPATH is injected by PyInstaller and points at packaging/; the repo root is
# its parent and holds run.py (the shim onto mixstem.run:main).
REPO_ROOT = Path(SPECPATH).resolve().parent  # noqa: F821 - SPECPATH is a PyInstaller global
ENTRY = str(REPO_ROOT / "run.py")

datas = []
binaries = []
hiddenimports = []


def _merge(collected):
    """Fold a (datas, binaries, hiddenimports) triple from collect_all in."""
    d, b, h = collected
    datas.extend(d)
    binaries.extend(b)
    hiddenimports.extend(h)


# ── The heavy audio stack ────────────────────────────────────────────────────
# torch / torchaudio: hidden imports + dynamic libs + data files. The
# pyinstaller-hooks-contrib hooks handle the C++ extensions and most dynamic
# libs, but collect_all is the belt-and-braces the task calls for.
_merge(collect_all("torch"))
_merge(collect_all("torchaudio"))

# demucs: has no bundled hook. It ships remote model *config* (remote/*.yaml,
# remote/files.txt) that stems.py resolves via ``Path(demucs.__file__).parent /
# "remote"``, and it does pkg_resources / importlib lookups internally.
_merge(collect_all("demucs"))

# librosa: lazy_loader-based public API + data files (example registry, util
# data). Bundled hook exists; collect_all guarantees the lazy submodules resolve
# once frozen.
_merge(collect_all("librosa"))

# soundfile: the libsndfile dylib rides along as a data/binary file. The bundled
# hook already collects it; collect_data_files is explicit per the task.
datas += collect_data_files("soundfile")

# ── The MixStem package's own non-code assets ────────────────────────────────
# Flask serves these from mixstem/web/{templates,static}; PyInstaller follows
# the Python imports but never these files, so add them by hand at the same
# package-relative path the app expects (mixstem/web/...).
datas += [
    (str(REPO_ROOT / "mixstem" / "web" / "templates"), "mixstem/web/templates"),
    (str(REPO_ROOT / "mixstem" / "web" / "static"), "mixstem/web/static"),
]

# ── Hidden imports the module graph misses ───────────────────────────────────
# demucs pulls these lazily / via strings; collect their submodules so the API
# path (demucs.api -> demucs.apply / demucs.pretrained / demucs.htdemucs) is
# whole. dora / openunmix / omegaconf are training-only extras that are NOT
# installed here and are guarded by try/except in demucs, so they are
# deliberately absent (see the excludes note below).
hiddenimports += collect_submodules("demucs")
# scipy submodules used by librosa's structural segmentation (scipy.linalg,
# scipy.ndimage, scipy.sparse.csgraph) — usually caught by hooks, pinned here.
hiddenimports += [
    "scipy.linalg",
    "scipy.ndimage",
    "scipy.sparse.csgraph",
    "scipy.special.cython_special",
    # librosa -> numba path + sklearn (used by librosa clustering utilities).
    "sklearn.utils._typedefs",
    "sklearn.neighbors._partition_nodes",
]

# De-dup hidden imports (collect_all + collect_submodules overlap).
hiddenimports = sorted(set(hiddenimports))

# Training-only demucs extras that are not installed. Excluding them silences
# "module not found" noise without changing behaviour (the api/inference path
# never touches them).
excludes = [
    "dora",
    "omegaconf",
    "hydra",
    "openunmix",
    "tkinter",
    "matplotlib",
]


block_cipher = None

a = Analysis(  # noqa: F821 - Analysis is a PyInstaller global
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
    name="mixstem-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,  # headless Flask server; stdout/stderr are the app's log.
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
    name="mixstem-backend",
)
