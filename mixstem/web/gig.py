"""Gig mode — the one-drop pipeline, folded into the MixStem app.

THE PROCESS (validated 2026-08-18, do not diverge from it):
    track in (watch-folder / drop)
      → analyse  (merge #1 + vocal-stem hook refine #2, in `audio/analysis.py`)
      → edit     (Quick Hit / Short Edit / Intro-Outro with the drums→melody runways,
                  4-drums→4-drums+melody intro / 4-drums+melody→8-drums-fade outro)
      → master + cues (ReadySet PN-Match + Serato Markers2 on the block boundaries)
      → gig-ready file out

This module is UI/orchestration ONLY. Every edit is created by the shared engine via the
in-process :class:`JobRunner` (`runner.submit_analysis` / `runner.submit_render`) and the
shared arrangement builder — the exact same code the Studio screen uses. Gig and Studio
cannot diverge because there is one engine. This replaces the standalone EditFlow app; the
one remaining shell-out (ReadySet master/cues) is what Phase 2 ports in natively.
"""
from __future__ import annotations

import json
import logging
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable


def _reveal_in_file_manager(path: str) -> None:
    """Show a file in the OS file manager — cross-platform (Windows + Mac + Linux)."""
    p = str(path)
    if sys.platform == "darwin":
        subprocess.run(["open", "-R", p])
    elif sys.platform.startswith("win"):
        subprocess.run(["explorer", "/select,", p])  # noqa: S603,S607
    else:
        subprocess.run(["xdg-open", str(Path(p).parent)])

from flask import Flask, Response, jsonify, request, send_file

from .. import config

log = logging.getLogger("mixstem.gig")

DEFAULT_OUT = str(Path.home() / "Music" / "Groovix Prepped")
AUDIO_EXT = {".mp3", ".wav", ".aiff", ".aif", ".m4a", ".flac"}

PRESETS = {  # Gig UI key -> engine template name
    "QH": "Quick Hit",
    "SE": "Short Edit",
    "FULL": "Intro-Outro",
}
_PLABEL = {"QH": "Quick Hit", "SE": "Short Edit", "FULL": "Full Edit"}

# Rough per-stage seconds, for a smooth time-based progress bar.
_EST = {"receive": 1.0, "analyse": 34.0, "render": 8.0, "master": 40.0}


class GigCancelled(Exception):
    """Raised inside the pipeline when the user cancels a running gig job."""


def _eta_seconds(presets: list[str], clean_og: bool) -> float:
    per = _EST["render"] + _EST["master"]
    return (
        _EST["receive"]
        + _EST["analyse"]
        + (_EST["master"] if clean_og else 0.0)
        + len(presets) * per
    )


def _mk_stages(presets: list[str], clean_og: bool) -> list[dict]:
    stages = [
        {"key": "receive", "label": "Received", "state": "pending", "detail": "", "est": _EST["receive"]},
        {"key": "analyse", "label": "Analyze — beatgrid · sections · stems", "state": "pending", "detail": "", "est": _EST["analyse"]},
    ]
    if clean_og:
        stages.append({"key": "og", "label": "Clean & Cue — original", "state": "pending", "detail": "", "est": _EST["master"]})
    for pk in presets:
        lbl = _PLABEL[pk]
        stages.append({"key": f"render_{pk}", "label": f"Render — {lbl}", "state": "pending", "detail": "", "est": _EST["render"]})
        stages.append({"key": f"master_{pk}", "label": f"Master + cues — {lbl}", "state": "pending", "detail": "", "est": _EST["master"]})
    return stages


class GigService:
    """The gig queue, watch folder, and pipeline — all driving the shared engine."""

    def __init__(self, app: Flask, get_runner: Callable[[], Any]):
        self.app = app
        self.get_runner = get_runner
        self.jobs: dict[str, dict] = {}
        self.order: list[str] = []
        self.work_q: "queue.Queue[str]" = queue.Queue()
        self.lock = threading.Lock()

        # watch-folder state (persisted next to the app's other state)
        self.watch_file = config.STATE_DIR / "gig_watch.json" if hasattr(config, "STATE_DIR") else config.CACHE_DIR / "gig_watch.json"
        self.watch = {
            "enabled": False, "folder": "", "mode": "review",  # review | auto
            "presets": ["QH"], "clean_og": True, "out_dir": DEFAULT_OUT,
        }
        self.watch_interval = 3.0
        self.stable_scans = 3
        self.baseline_grace = 180.0
        self.temp_name_re = re.compile(r"^\d{6,}$")  # long numeric temp names (still downloading)
        self.partial_suffix = (".part", ".crdownload", ".download", ".tmp", ".ytdl", ".!ut", ".opdownload")
        self._proc: list[str] = []
        self._proc_set: set[str] = set()
        self._stable: dict[str, tuple] = {}
        self._ingested: set[str] = set()
        self._baseline_for: str | None = None
        self._watch_status = {"ok": True, "note": ""}
        self._upload_dir = config.CACHE_DIR / "gig_uploads"
        self._upload_dir.mkdir(parents=True, exist_ok=True)

        self._load_watch()
        threading.Thread(target=self._watch_loop, daemon=True).start()
        threading.Thread(target=self._worker, daemon=True).start()

    # ── engine helpers (in-process, the shared pipeline) ─────────────────────
    def _poll(self, job_id: str, on_step, gig_job: dict | None = None, timeout: float = 900.0) -> dict:
        runner = self.get_runner()
        if gig_job is not None:
            gig_job["cur_engine_job"] = job_id
        t0 = time.time()
        while True:
            if gig_job is not None and gig_job.get("cancel"):
                try:
                    runner.cancel(job_id)   # stop the underlying engine work too
                except Exception:  # noqa: BLE001
                    pass
                raise GigCancelled()
            snap = runner.snapshot(job_id)
            if snap is None:
                raise RuntimeError("job vanished from the queue")
            on_step(snap)
            if snap.get("is_terminal"):
                if snap.get("state") == "error" or snap.get("error"):
                    raise RuntimeError(snap.get("error") or "the engine could not finish this step")
                return snap
            if time.time() - t0 > timeout:
                raise RuntimeError("engine step timed out")
            time.sleep(1.0)

    def _analyse(self, job: dict) -> str:
        """Submit an analysis to the shared engine and return the analysis id."""
        runner = self.get_runner()
        tpl = PRESETS[job["presets"][0]] if job["presets"] else "Quick Hit"
        aj = runner.submit_analysis(job["src_path"], template_name=tpl)

        def on_a(snap):
            steps = [s for s in snap.get("steps", []) if s.get("state") != "queued"]
            cur = next((s for s in reversed(steps) if s.get("state") == "running"), None) or (steps[-1] if steps else None)
            if cur:
                self._set(job, "analyse", detail=f"{cur.get('label')} — {cur.get('detail') or cur.get('state')}")

        self._poll(aj.id, on_a, gig_job=job)
        return aj.id

    def _build_plan(self, aid: str, template: str):
        from ..arrangement.builder import build_arrangement
        from ..arrangement.model import attach_best_loop

        rec = self.get_runner().record(aid)
        if rec is None or rec.analysis is None:
            raise RuntimeError("analysis is no longer in memory")
        build = build_arrangement(rec.analysis, template)
        attach_best_loop(build.plan, rec.loop_candidates)
        return rec, build

    def _cue_points_from_plan(self, rec, build) -> list[dict]:
        """Serato cues on each block boundary (Start / Hook / Verse / …)."""
        spb = float(rec.analysis.beatgrid.seconds_per_bar)
        pts, ob = [], 0
        for i, b in enumerate(build.plan.blocks):
            label = "Start" if i == 0 else (b.name or f"Cue {i+1}").replace("Drums ", "")
            pts.append({"t": round(ob * spb, 3), "label": label})
            ob += int(b.length_bars or 0)
        return pts[:8]

    def _cue_points_from_sections(self, rec) -> list[dict]:
        """Cues from the original's section map (for the Clean & Cue output)."""
        bars = list(rec.analysis.beatgrid.bars or [])
        pts = []
        for s in rec.analysis.sections:
            sb = int(s.start_bar)
            if 0 <= sb < len(bars):
                pts.append({"t": round(float(bars[sb]), 3), "label": str(s.label).capitalize()})
        return pts[:8]

    def _master(self, in_path: str, out_path: Path, cue_points: list[dict],
                bpm: float | None, bar_times: list[float] | None) -> str:
        """PN-Match master + Serato Markers2 cues — native, in-process (Windows + Mac)."""
        from ..prep import master_and_cue

        res = master_and_cue(
            in_path, out_path, bpm=bpm, cue_points=cue_points,
            bar_times=bar_times, bpmlock=True,
        )
        return str(res.get("n_cues_placed", "?"))

    # ── the pipeline ─────────────────────────────────────────────────────────
    def _make_og(self, job: dict, aid: str, out_dir: Path, edit: dict) -> None:
        rec = self.get_runner().record(aid)
        self._set(job, "og", state="active", detail="PN-Match mastering…")
        pts: list[dict] = []
        try:
            pts = self._cue_points_from_sections(rec)
            edit["cue_points"] = pts
        except Exception:
            pts = []
        bpm = float(rec.analysis.beatgrid.bpm) if rec and rec.analysis else None
        bars = list(rec.analysis.beatgrid.bars or []) if rec and rec.analysis else []
        final_path = out_dir / Path(job["src_path"]).name
        ncues = self._master(job["src_path"], final_path, pts, bpm, bars)
        self._set(job, "og", state="done", detail=f"mastered · {ncues} cues")
        edit["output"] = str(final_path)

    def _make_edit(self, job: dict, aid: str, pk: str, out_dir: Path, edit: dict) -> None:
        runner = self.get_runner()
        template = PRESETS[pk]
        rk, mk = f"render_{pk}", f"master_{pk}"

        self._set(job, rk, state="active", detail="separating + splicing…")
        rec, build = self._build_plan(aid, template)
        rj = runner.submit_render(analysis_id=aid, plan=build.plan, template_name=template, output_format="mp3")
        self._poll(rj.id, lambda s: self._set(job, rk, detail=f"{s.get('message') or ''} {int((s.get('progress') or 0)*100)}%".strip()), gig_job=job)
        snap = runner.snapshot(rj.id)
        edit_path = (snap or {}).get("output_path")
        if not edit_path or not Path(edit_path).exists():
            raise RuntimeError("Render finished but produced no file.")
        final_name = Path(edit_path).name
        self._set(job, rk, state="done", detail=final_name)

        self._set(job, mk, state="active", detail="PN-Match mastering…")
        pts: list[dict] = []
        try:
            pts = self._cue_points_from_plan(rec, build)
            edit["cue_points"] = pts
        except Exception:
            pts = []
        bpm = float(rec.analysis.beatgrid.bpm) if rec and rec.analysis else None
        bars = list(rec.analysis.beatgrid.bars or []) if rec and rec.analysis else []
        final_path = out_dir / final_name
        ncues = self._master(edit_path, final_path, pts, bpm, bars)
        self._set(job, mk, state="done", detail=f"mastered · {ncues} cues")
        edit["output"] = str(final_path)

    def _run_pipeline(self, jid: str) -> None:
        job = self.jobs[jid]
        out_dir = Path(job["out_dir"]).expanduser()
        try:
            if job.get("cancel"):
                raise GigCancelled()
            out_dir.mkdir(parents=True, exist_ok=True)
            self._set(job, "receive", state="done", detail=Path(job["src_path"]).name)

            self._set(job, "analyse", state="active", detail="starting…")
            aid = self._analyse(job)
            job["analysis_id"] = aid   # reused if the user adds an edit mid-flight
            self._set(job, "analyse", state="done", detail="beatgrid · sections · stems ready")

            if job.get("clean_og"):
                edit = {"preset": "OG", "label": "Clean", "output": None, "cue_points": [], "error": None, "done": False}
                with self.lock:
                    job["edits"].append(edit)
                try:
                    self._make_og(job, aid, out_dir, edit)
                    edit["done"] = True
                except GigCancelled:
                    raise
                except Exception as e:  # noqa: BLE001
                    edit["error"] = str(e)
                    self._set(job, "og", state="error", detail=str(e))

            # Index-based loop so a preset appended mid-run (POST /api/gig/add) is picked up.
            done_presets: set[str] = set()
            i = 0
            while i < len(job["presets"]):
                if job.get("cancel"):
                    raise GigCancelled()
                pk = job["presets"][i]
                i += 1
                if pk in done_presets:
                    continue
                done_presets.add(pk)
                edit = {"preset": pk, "label": _PLABEL[pk], "output": None, "cue_points": [], "error": None, "done": False}
                with self.lock:
                    job["edits"].append(edit)
                try:
                    self._make_edit(job, aid, pk, out_dir, edit)
                    edit["done"] = True
                except GigCancelled:
                    raise
                except Exception as e:  # noqa: BLE001 — one preset failing shouldn't sink the rest
                    edit["error"] = str(e)
                    self._set(job, f"render_{pk}", state="error", detail=str(e))
                    self._set(job, f"master_{pk}", state="error", detail="")
            with self.lock:
                job["done"] = True
        except GigCancelled:
            with self.lock:
                job["cancelled"] = True
                for s in job["stages"]:
                    if s["state"] == "active":
                        s["state"] = "pending"
                        s["detail"] = "cancelled"
        except Exception as e:  # noqa: BLE001
            with self.lock:
                job["error"] = str(e)
                for s in job["stages"]:
                    if s["state"] == "active":
                        s["state"] = "error"
                        s["detail"] = str(e)

    def _worker(self) -> None:
        while True:
            jid = self.work_q.get()
            job = self.jobs.get(jid)
            if job is not None and not job.get("cancel") and job.get("state") != "cancelled":
                job["state"] = "active"
                job["started"] = time.time()
                try:
                    self._run_pipeline(jid)
                except Exception as e:  # noqa: BLE001
                    job["error"] = str(e)
                job["state"] = ("cancelled" if job.get("cancelled")
                                else "error" if job.get("error") else "done")
                job["finished"] = time.time()
            elif job is not None:
                job["state"] = "cancelled"   # cancelled while still queued
                job["finished"] = time.time()
            self.work_q.task_done()

    # ── job lifecycle ────────────────────────────────────────────────────────
    def _set(self, job: dict, key: str, **kw) -> None:
        with self.lock:
            for s in job["stages"]:
                if s["key"] == key:
                    s.update(kw)
                    break

    def spawn(self, filename: str, place, presets: list[str], out_dir: str,
              clean_og: bool, source: str = "drop", autostart: bool = True) -> tuple[str, float]:
        presets = [p for p in presets if p in PRESETS]
        if not presets and not clean_og:
            clean_og = True
        jid = uuid.uuid4().hex[:8]
        updir = self._upload_dir / jid
        updir.mkdir(parents=True, exist_ok=True)
        dest = updir / Path(filename).name
        place(dest)
        eta = round(_eta_seconds(presets, clean_og), 1)
        with self.lock:
            self.jobs[jid] = {
                "id": jid, "filename": Path(filename).name, "presets": presets,
                "out_dir": out_dir, "src_path": str(dest), "clean_og": clean_og,
                "source": source, "stages": _mk_stages(presets, clean_og),
                "edits": [], "done": False, "error": None,
                "state": "queued" if autostart else "pending",
                "created": time.time(), "started": None, "eta_sec": eta,
            }
            self.order.append(jid)
        if autostart:
            self.work_q.put(jid)
        return jid, eta

    def _job_view(self, job: dict) -> dict:
        stages = job.get("stages") or []
        tot = sum(s.get("est", 1) for s in stages) or 1
        w = {"pending": 0, "active": 0.5, "done": 1, "error": 1}
        prog = sum(s.get("est", 1) * w.get(s["state"], 0) for s in stages) / tot
        active = next((s for s in stages if s["state"] == "active"), None)
        state = job.get("state", "queued")
        started = job.get("started")
        label = (job["error"] if job.get("error")
                 else "Cancelled" if state == "cancelled"
                 else "Waiting for you" if state == "pending"
                 else (active["label"] if active else ("Done" if state == "done" else "Queued")))
        return {
            "id": job["id"], "filename": job["filename"], "presets": job["presets"],
            "clean_og": bool(job.get("clean_og")), "source": job.get("source", "drop"),
            "state": state, "progress": round(prog, 3), "label": label,
            "eta_sec": job.get("eta_sec"),
            "elapsed": round(time.time() - started, 1) if started else 0,
            "error": job.get("error"), "edits": job.get("edits") or [],
        }

    def _edit(self, job: dict | None, idx: int):
        edits = (job or {}).get("edits") or []
        return edits[idx] if job and 0 <= idx < len(edits) else None

    # ── watch folder ─────────────────────────────────────────────────────────
    def _sig(self, p: Path) -> str:
        st = p.stat()
        return f"{p.name}|{st.st_size}|{int(st.st_mtime)}"

    def _mark_processed(self, sig: str) -> None:
        if sig in self._proc_set:
            return
        self._proc_set.add(sig)
        self._proc.append(sig)
        if len(self._proc) > 5000:
            drop = self._proc[:-5000]
            del self._proc[:-5000]
            self._proc_set.difference_update(drop)

    def _load_watch(self) -> None:
        try:
            d = json.loads(self.watch_file.read_text())
            cfg = d.get("config") or {}
            self.watch.update({k: cfg[k] for k in self.watch if k in cfg})
            self._proc = list(d.get("processed") or [])
            self._proc_set = set(self._proc)
        except (OSError, ValueError):
            pass

    def _save_watch(self) -> None:
        try:
            self.watch_file.parent.mkdir(parents=True, exist_ok=True)
            self.watch_file.write_text(json.dumps({"config": self.watch, "processed": self._proc}, indent=2))
        except OSError:
            pass

    def _is_temp_name(self, p: Path) -> bool:
        return bool(self.temp_name_re.match(p.stem))

    def _iter_files(self, folder: Path):
        try:
            for p in folder.rglob("*"):
                try:
                    if p.is_file() and not any(part.startswith(".") for part in p.relative_to(folder).parts):
                        yield p
                except OSError:
                    continue
        except OSError:
            return

    def _scan(self, folder: Path) -> list[Path]:
        return [p for p in self._iter_files(folder)
                if p.suffix.lower() in AUDIO_EXT and p.suffix.lower() not in self.partial_suffix
                and not self._is_temp_name(p)]

    def _ingest(self, p: Path, sig: str) -> None:
        self._mark_processed(sig)
        self._save_watch()
        presets = [x for x in (self.watch.get("presets") or []) if x in PRESETS]
        out_dir = self.watch.get("out_dir") or DEFAULT_OUT
        auto = self.watch.get("mode") == "auto"
        self.spawn(p.name, lambda d: shutil.copy2(p, d), presets, out_dir,
                   bool(self.watch.get("clean_og", True)), source="watch", autostart=auto)

    def _consider(self, p: Path) -> None:
        try:
            st = p.stat()
        except OSError:
            return
        key = str(p)
        if key in self._ingested:
            return
        sig = f"{p.name}|{st.st_size}|{int(st.st_mtime)}"
        if sig in self._proc_set:
            return
        prev = self._stable.get(key)
        cur = (st.st_size, int(st.st_mtime))
        if st.st_size <= 0 or prev is None or prev[:2] != cur:
            self._stable[key] = (cur[0], cur[1], 1)
            return
        held = prev[2] + 1
        if held < self.stable_scans:
            self._stable[key] = (cur[0], cur[1], held)
            return
        self._ingest(p, sig)
        self._ingested.add(key)
        self._stable.pop(key, None)

    def _watch_loop(self) -> None:
        while True:
            try:
                if self.watch.get("enabled") and self.watch.get("folder"):
                    folder = Path(self.watch["folder"]).expanduser()
                    if folder.is_dir():
                        self._watch_status.update(ok=True, note="")
                        files = self._scan(folder)
                        if self._baseline_for != str(folder):
                            now = time.time()
                            for p in files:
                                try:
                                    if now - p.stat().st_mtime > self.baseline_grace:
                                        self._mark_processed(self._sig(p))
                                except OSError:
                                    pass
                            self._baseline_for = str(folder)
                            self._save_watch()
                        else:
                            present = {str(p) for p in files}
                            for gone in [k for k in self._ingested if k not in present]:
                                self._ingested.discard(gone)
                            for gone in [k for k in self._stable if k not in present]:
                                self._stable.pop(gone, None)
                            for p in files:
                                self._consider(p)
                    else:
                        self._watch_status.update(ok=False, note="folder not found")
            except Exception as e:  # noqa: BLE001
                self._watch_status.update(ok=False, note=str(e))
            time.sleep(self.watch_interval)

    def watch_view(self) -> dict:
        folder = self.watch.get("folder") or ""
        exists = bool(folder) and Path(folder).expanduser().is_dir()
        return {
            **{k: self.watch[k] for k in ("enabled", "folder", "mode", "presets", "clean_og", "out_dir")},
            "folder_exists": exists, "status_ok": self._watch_status["ok"],
            "status_note": self._watch_status["note"], "seen": len(self._proc_set),
        }


def register_gig(app: Flask, get_runner: Callable[[], Any]) -> GigService:
    """Mount the Gig-mode endpoints + threads on ``app``. Returns the service."""
    svc = GigService(app, get_runner)

    @app.get("/gig")
    def gig_page() -> Response:
        from flask import render_template

        return render_template("gig.html")

    @app.get("/api/gig/health")
    def gig_health() -> Response:
        # Served BY the engine, and master+cues are native now — both always up.
        return jsonify({"mixstem": True, "master": True, "default_out": DEFAULT_OUT})

    @app.post("/api/gig/run")
    def gig_run() -> Response:
        f = request.files.get("file")
        raw = request.form.get("presets", request.form.get("preset", ""))
        presets = [p.strip().upper() for p in raw.split(",") if p.strip()]
        presets = [p for p in presets if p in PRESETS]
        out_dir = request.form.get("out_dir") or DEFAULT_OUT
        clean_og = (request.form.get("clean_og") or "1").lower() in ("1", "true", "on", "yes")
        if f is None or not f.filename:
            return jsonify({"error": "No file dropped."}), 400
        if Path(f.filename).suffix.lower() not in AUDIO_EXT:
            return jsonify({"error": f"{f.filename} isn't an audio file."}), 415
        jid, eta = svc.spawn(f.filename, lambda d: f.save(d), presets, out_dir, clean_og, source="drop")
        return jsonify({"id": jid, "eta_sec": eta})

    @app.get("/api/gig/queue")
    def gig_queue() -> Response:
        with svc.lock:
            order = list(svc.order)
        return jsonify({"jobs": [svc._job_view(svc.jobs[j]) for j in order if j in svc.jobs]})

    @app.post("/api/gig/clear-done")
    def gig_clear_done() -> Response:
        with svc.lock:
            svc.order[:] = [j for j in svc.order if svc.jobs.get(j, {}).get("state") in ("queued", "active", "pending")]
        return jsonify({"ok": True})

    @app.post("/api/gig/cancel/<jid>")
    def gig_cancel(jid: str) -> Response:
        """Cancel a running or queued job. Finished edits already written are kept."""
        job = svc.jobs.get(jid)
        if not job:
            return jsonify({"ok": False, "error": "unknown job"}), 404
        state = job.get("state")
        if state in ("done", "error", "cancelled"):
            return jsonify({"ok": False, "error": "already finished"}), 409
        if state == "pending":                       # a watch card → same as dismiss
            with svc.lock:
                job["state"] = "cancelled"
            return jsonify({"ok": True})
        with svc.lock:
            job["cancel"] = True                     # the pipeline poll loop honors this
        eng = job.get("cur_engine_job")
        if eng:
            try:
                svc.get_runner().cancel(eng)         # stop the underlying engine step now
            except Exception:  # noqa: BLE001
                pass
        return jsonify({"ok": True})

    @app.post("/api/gig/add/<jid>")
    def gig_add(jid: str) -> Response:
        """Add a DJ edit type to a running or queued job — it reuses the shared analysis +
        cached stems, so nothing re-analyzes. Body: {presets:[...]} and/or {clean_og:true}."""
        job = svc.jobs.get(jid)
        if not job:
            return jsonify({"ok": False, "error": "unknown job"}), 404
        if job.get("state") not in ("active", "queued"):
            return jsonify({"ok": False, "error": "job is not running"}), 409
        body = request.get_json(silent=True) or {}
        add = [p for p in (body.get("presets") or []) if p in PRESETS]
        with svc.lock:
            added = []
            for pk in add:
                if pk not in job["presets"]:
                    job["presets"].append(pk)        # the index-based loop will pick it up
                    job["stages"].append({"key": f"render_{pk}", "label": f"Render — {_PLABEL[pk]}",
                                          "state": "pending", "detail": "", "est": _EST["render"]})
                    job["stages"].append({"key": f"master_{pk}", "label": f"Master + cues — {_PLABEL[pk]}",
                                          "state": "pending", "detail": "", "est": _EST["master"]})
                    added.append(pk)
            job["eta_sec"] = round(_eta_seconds(job["presets"], job.get("clean_og", False)), 1)
        return jsonify({"ok": True, "added": added})

    @app.post("/api/gig/approve/<jid>")
    def gig_approve(jid: str) -> Response:
        job = svc.jobs.get(jid)
        if not job or job.get("state") != "pending":
            return jsonify({"ok": False, "error": "not a pending job"}), 404
        body = request.get_json(silent=True) or {}
        with svc.lock:
            if "presets" in body:
                job["presets"] = [p for p in body["presets"] if p in PRESETS]
            if "clean_og" in body:
                job["clean_og"] = bool(body["clean_og"])
            if not job["presets"] and not job["clean_og"]:
                job["clean_og"] = True
            job["stages"] = _mk_stages(job["presets"], job["clean_og"])
            job["eta_sec"] = round(_eta_seconds(job["presets"], job["clean_og"]), 1)
            job["state"] = "queued"
        svc.work_q.put(jid)
        return jsonify({"ok": True})

    @app.post("/api/gig/dismiss/<jid>")
    def gig_dismiss(jid: str) -> Response:
        job = svc.jobs.get(jid)
        if not job or job.get("state") != "pending":
            return jsonify({"ok": False, "error": "not a pending job"}), 404
        with svc.lock:
            job["state"] = "dismissed"
            if jid in svc.order:
                svc.order.remove(jid)
        shutil.rmtree(svc._upload_dir / jid, ignore_errors=True)
        return jsonify({"ok": True})

    @app.get("/api/gig/watch")
    def gig_watch_get() -> Response:
        return jsonify(svc.watch_view())

    @app.post("/api/gig/watch")
    def gig_watch_set() -> Response:
        body = request.get_json(silent=True) or {}
        old = svc.watch.get("folder")
        for k in ("enabled", "folder", "mode", "presets", "clean_og", "out_dir"):
            if k in body:
                svc.watch[k] = body[k]
        svc.watch["mode"] = "auto" if svc.watch.get("mode") == "auto" else "review"
        svc.watch["presets"] = [p for p in (svc.watch.get("presets") or []) if p in PRESETS]
        if svc.watch.get("folder") != old:
            svc._baseline_for = None
        svc._save_watch()
        return jsonify(svc.watch_view())

    @app.post("/api/gig/reveal/<jid>/<int:idx>")
    def gig_reveal(jid: str, idx: int) -> Response:
        e = svc._edit(svc.jobs.get(jid), idx)
        if e and e.get("output") and Path(e["output"]).exists():
            _reveal_in_file_manager(e["output"])
            return jsonify({"ok": True})
        return jsonify({"ok": False}), 404

    @app.get("/api/gig/audio/<jid>/<int:idx>")
    def gig_audio(jid: str, idx: int):
        e = svc._edit(svc.jobs.get(jid), idx)
        if not e or not e.get("output") or not Path(e["output"]).exists():
            return jsonify({"ok": False}), 404
        return send_file(e["output"], mimetype="audio/mpeg", conditional=True)

    @app.post("/api/gig/scrap/<jid>/<int:idx>")
    def gig_scrap(jid: str, idx: int) -> Response:
        e = svc._edit(svc.jobs.get(jid), idx)
        if e and e.get("output"):
            try:
                Path(e["output"]).unlink(missing_ok=True)
                e["output"] = None
                return jsonify({"ok": True})
            except OSError as err:
                return jsonify({"ok": False, "error": str(err)}), 500
        return jsonify({"ok": False}), 404

    log.info("gig mode mounted (native master + cues)")
    return svc
