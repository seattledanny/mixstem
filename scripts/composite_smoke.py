#!/usr/bin/env python3
"""Close the one gap the build's integration agent flagged: a FULL arrangement
render-to-file that CONTAINS an inserted 6-stem custom block (with per-stem pitch).

Every constituent was already proven separately; this runs the exact composite a DJ
gets when they build a section and hit "Render edit", and measures the output.
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from mixstem import config, db
from mixstem.arrangement import model as amodel
from mixstem.arrangement.builder import build_arrangement, insert_custom_section
from mixstem.audio import io as audio_io, loops as loops_mod
from mixstem.audio.analysis import LibrosaAnalyzer
from mixstem.audio.render import StemRenderer
from mixstem.audio.stems import DemucsSeparator, session_cache_dir_for
from mixstem.contracts import CustomSectionSpec, StemLayer, RenderRequest
from mixstem.web.jobs import output_path_for

TRACK = Path(sys.argv[1] if len(sys.argv) > 1 else
             os.environ.get("MIXSTEM_TEST_TRACK", str(Path.home() / "Music" / "test-track.mp3")))
SR = 44100


def main() -> int:
    st = config.load_settings()
    print(f"track: {TRACK.name}")

    # 1. analyse
    analysis = LibrosaAnalyzer().analyze(TRACK)
    grid = analysis.beatgrid
    print(f"  {grid.bpm:.1f} BPM · {len(analysis.sections.sections)} sections")

    # 2. six stems (kept; cached from the earlier prepare → fast)
    sep = DemucsSeparator(six_stem=True)
    with db.connect() as conn:
        stems = sep.separate_session(TRACK, conn=conn)
    print(f"  stems: {stems.available} · has_six={stems.has_six_stems}")
    assert stems.has_six_stems, "need 6 stems"

    # 3. Wedding Extended plan, then insert an 8-bar screwed chorus at index 2
    build = build_arrangement(analysis, "Wedding Extended")
    plan = build.plan
    chorus = next((s for s in analysis.sections.sections if s.label == "chorus"), None)
    spec = CustomSectionSpec(
        name="Chorus (screwed)", length_bars=8,
        src_start_bar=chorus.start_bar if chorus else 8, source_label="chorus",
        layers={
            "drums": StemLayer(on=True), "bass": StemLayer(on=True),
            "other": StemLayer(on=False), "vocals": StemLayer(on=True, pitch_st=-5.0),
            "guitar": StemLayer(on=True), "piano": StemLayer(on=True),
        },
        section_pitch_st=0.0,
    )
    ins = insert_custom_section(plan, spec, 2, seconds_per_bar=grid.seconds_per_bar,
                                drift_bpm=grid.drift_bpm)
    plan = ins.plan
    custom = next(b for b in plan.blocks if b.name == "Chorus (screwed)")
    print(f"  inserted '{custom.name}': vocals pitch={custom.pitch('vocals')}, "
          f"other level={custom.level('other')}, plan now {len(plan.blocks)} blocks")

    # 4. full render of the plan CONTAINING the custom block, using the 6 stems.
    # Attach loop candidates to the generated blocks (the builder leaves loop_from
    # null by design — loops come from the stems, which only exist now).
    search = loops_mod.DrumLoopFinder().search(stems, grid, sections=analysis.sections)
    flat = []
    for length in sorted(search.by_length, reverse=True):
        flat.extend(search.by_length[length][:4])
    flat.sort(key=lambda c: c.score, reverse=True)
    candidates = flat[:12]
    attached = amodel.attach_best_loop(plan, candidates)
    print(f"  attached loops to {attached} generated blocks")
    out = output_path_for(TRACK, output_dir=st.resolved_output_dir(),
                          output_format=st.output_format,
                          suffix_label="Custom Composite")
    out.parent.mkdir(parents=True, exist_ok=True)
    req = RenderRequest(plan=plan, stems=stems, output_path=out,
                        crossfade_ms=st.crossfade_ms, loop_variation=st.loop_variation,
                        target_lufs=st.target_lufs, output_format=st.output_format,
                        sample_rate=SR, keep_stems=True)
    t0 = time.monotonic()
    result = StemRenderer(grid, loop_candidates=candidates or None).render(req, beatgrid=grid)
    print(f"  rendered in {time.monotonic()-t0:.1f}s → {result.output_path}")

    # 5. measure
    p = Path(result.output_path)
    ok = True
    info = audio_io.probe(p)
    exists = p.is_file() and p.stat().st_size > 0
    print(f"\n  [{'PASS' if exists else 'FAIL'}] output exists: {p.name} "
          f"({p.stat().st_size/1e6:.1f} MB)"); ok &= exists
    dur_ok = abs(info.duration_sec - (result.duration_sec or 0)) < 1.0
    print(f"  [{'PASS' if dur_ok else 'FAIL'}] duration: "
          f"{info.duration_sec:.1f}s (result said {result.duration_sec:.1f}s)"); ok &= dur_ok
    peak = result.peak_dbfs
    clip_ok = peak is not None and peak < -0.1
    print(f"  [{'PASS' if clip_ok else 'FAIL'}] no clipping: peak {peak:.2f} dBFS "
          f"· LUFS {result.lufs}"); ok &= clip_ok
    print(f"\n  {'ALL PASS' if ok else 'FAILED'} — composite render "
          f"(full edit + 6-stem pitched custom block)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
