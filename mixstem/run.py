#!/usr/bin/env python3
"""MixStem launcher — Flask on a free port, pywebview around it.

    python run.py                # desktop window (pywebview)
    python run.py --web          # browser only, for development
    python run.py --web --open   # …and open a tab
    python -m mixstem.run --web  # same thing, from the installed package

The repo-root ``run.py`` is a shim onto :func:`main` here, so the launcher ships inside the
package (importable by a py2app/PyInstaller bundle) while ``python run.py`` still works in
a checkout.

Why a free port rather than a fixed one
---------------------------------------
Two MixStem windows, a leftover process from a crash, or any other app squatting on a
convention port all produce the same bug: the new window silently talks to the *old*
server, so the queue shows someone else's jobs and renders land in the wrong folder.
Binding to port 0 lets the OS hand out a port nobody owns, and the launcher passes that
exact number to the webview — there is no shared constant to get out of sync. (CrateScrape
shipped the fixed-port version of this and the stale-server bug it caused is documented in
the vault; this is that lesson applied.)

Shutdown
--------
The window's ``closed`` event cancels every in-flight job and stops the worker pools before
the process exits. The renderer writes atomically, so a render killed mid-flight leaves no
half-length "[Extended Mix]" in the user's music folder — only a temp file the OS reclaims.
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Sequence
from urllib.error import URLError
from urllib.request import urlopen

# Allows `python mixstem/run.py` (no package context) as well as `python -m mixstem.run`.
if __package__ in (None, ""):  # pragma: no cover - only on direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mixstem import __version__, config  # noqa: E402
from mixstem.web.app import create_app  # noqa: E402
from mixstem.web.jobs import get_runner  # noqa: E402

log = logging.getLogger("mixstem.run")

WINDOW_TITLE = "MixStem"
WINDOW_MIN_SIZE = (1040, 700)
WINDOW_SIZE = (1320, 880)

#: Extensions offered in the native "Choose a track" dialog. Matches
#: :data:`mixstem.web.app.AUDIO_EXTENSIONS`.
FILE_TYPES = ("Audio files (*.mp3;*.wav;*.aif;*.aiff;*.flac;*.m4a;*.ogg;*.opus)",)


def find_free_port(host: str = "127.0.0.1") -> int:
    """Ask the OS for a port nobody is using.

    Binding to 0 and reading the assigned port back is race-free enough for a desktop app:
    the window is the only client, and it is handed this number directly rather than
    guessing.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(sock.getsockname()[1])


def wait_for_server(url: str, *, timeout: float = 20.0) -> bool:
    """Poll ``/api/health`` until the server answers or ``timeout`` expires.

    WHY: opening the webview before Flask is listening shows the user a browser error page
    for the first second of every launch, which reads as a broken app.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=1.0) as response:  # noqa: S310 - localhost only
                if response.status == 200:
                    return True
        except (URLError, OSError):
            time.sleep(0.08)
    return False


def start_server(app: Any, host: str, port: int) -> threading.Thread:
    """Run Flask's dev server on a daemon thread.

    Werkzeug's server is the right choice here despite the warnings it prints: there is
    exactly one client, it is on loopback, and adding a production WSGI server to a desktop
    app buys nothing but a dependency. ``threaded=True`` matters — the frontend polls
    ``/api/job/<id>`` while a seam preview is rendering, and a single-threaded server would
    make the UI appear to hang.
    """

    def _serve() -> None:
        try:
            app.run(
                host=host,
                port=port,
                debug=False,
                use_reloader=False,
                threaded=True,
            )
        except Exception:  # pragma: no cover - only on a bind race
            log.exception("Flask server stopped")

    thread = threading.Thread(target=_serve, name="mixstem-flask", daemon=True)
    thread.start()
    return thread


def make_file_dialog(webview: Any) -> Any:
    """A callable the API can invoke to open the native file picker.

    Installed into ``app.config["FILE_DIALOG"]``. Kept as a closure rather than importing
    pywebview inside :mod:`mixstem.web.app` so the Flask layer stays importable — and
    testable — with no GUI toolkit present.
    """

    def _dialog() -> list[str]:
        windows = getattr(webview, "windows", None) or []
        if not windows:
            return []
        result = windows[0].create_file_dialog(
            webview.OPEN_DIALOG, allow_multiple=False, file_types=FILE_TYPES
        )
        if not result:
            return []
        return [str(p) for p in result]

    return _dialog


def run_desktop(app: Any, host: str, port: int, *, debug: bool = False) -> int:
    """Open the pywebview window. Blocks until the window closes."""
    try:
        import webview  # type: ignore[import-untyped]
    except ImportError:
        print(
            "pywebview is not installed. Run MixStem in a browser instead:\n"
            "    python run.py --web",
            file=sys.stderr,
        )
        return 2

    app.config["FILE_DIALOG"] = make_file_dialog(webview)

    url = f"http://{host}:{port}/"
    start_server(app, host, port)
    if not wait_for_server(f"{url}api/health"):
        print(f"MixStem's server did not come up on {url}", file=sys.stderr)
        return 1

    window = webview.create_window(
        WINDOW_TITLE,
        url,
        width=WINDOW_SIZE[0],
        height=WINDOW_SIZE[1],
        min_size=WINDOW_MIN_SIZE,
        background_color="#0E0F12",  # --bg from the Groovix dark theme; no white flash
        text_select=False,
        confirm_close=False,
    )

    def _on_closed() -> None:
        """Cancel work in flight before the interpreter goes away."""
        try:
            get_runner().shutdown(wait=False)
        except Exception:  # pragma: no cover - teardown best effort
            log.debug("runner shutdown raised during close", exc_info=True)

    window.events.closed += _on_closed

    try:
        webview.start(debug=debug)
    finally:
        _on_closed()
    return 0


def run_web(app: Any, host: str, port: int, *, open_browser: bool = False) -> int:
    """Serve in the foreground for browser-based development."""
    url = f"http://{host}:{port}/"
    print(f"MixStem {__version__} — {url}")
    print("  API:      " + url + "api/status")
    print("  Ctrl-C to stop")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)
    except KeyboardInterrupt:
        pass
    finally:
        get_runner().shutdown(wait=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """CLI surface."""
    parser = argparse.ArgumentParser(
        prog="mixstem",
        description="MixStem — the DJ Edit Factory.",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="run browser-only (no pywebview window) for development",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="port to bind (default: an unused one chosen by the OS)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind")
    parser.add_argument(
        "--open", action="store_true", help="open a browser tab (implies --web)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="verbose logging, error detail in API responses, webview inspector",
    )
    parser.add_argument("--version", action="version", version=f"MixStem {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Werkzeug logs one line per poll; at ~2 polls/second that buries everything else.
    logging.getLogger("werkzeug").setLevel(
        logging.INFO if args.debug else logging.WARNING
    )

    config.ensure_dirs()
    settings = config.load_settings()
    runner = get_runner(settings=settings)
    app = create_app(runner=runner, settings=settings, debug=args.debug)

    host = args.host
    port = args.port or find_free_port(host)

    if args.web or args.open:
        return run_web(app, host, port, open_browser=args.open)
    return run_desktop(app, host, port, debug=args.debug)


if __name__ == "__main__":
    # macOS: pywebview must own the main thread, which is why Flask runs on the worker.
    os.environ.setdefault("PYWEBVIEW_LOG", "warning")
    sys.exit(main())
