# MixStem

> **Unfinished work in progress. Fork it and play.**
> The audio engine works end to end, but the app around it is still being built: some screens are rough, nothing is signed or packaged, and it has only been run on one Mac. It's shared so other DJs and builders can pick it up, learn from it, or take it somewhere new.

**The DJ Edit Factory.** Drop in a 3-minute radio edit, get back a 6–8 minute extended mix
with a long drums-only intro and outro you can actually beat-mix in and out of.

Part of Groovix, a planned suite of DJ tools. Its sibling [TagDeck](https://github.com/seattledanny/tagdeck) (library manager) is also open source.

Status: **v0.1, working end to end on real records.** See
[Current state](#current-state--what-actually-works) for exactly what is proven and what
is not.

---

## The premise

The intro and outro are built from **the record's own stems** — separated with Demucs,
then looped and layered. Never generated from scratch.

That distinction is the whole product. Generative audio models produce a *different song
that vibes like yours*; they cannot match the record's key, swing, drum timbre and mix bus
closely enough to butt-splice, and the major ones reject commercial records at upload
anyway. Because every generated bar in a MixStem edit is made of the same audio as the
record, it matches by construction.

This is measurable, and the smoke test measures it: a 2-bar window cut from the rendered
intro cross-correlates at **0.99** against the record's own drums stem and **0.02–0.13**
against its vocals stem.

---

## Quick start

```bash
python3.13 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

Requires `ffmpeg` and `ffprobe` on PATH (`brew install ffmpeg`). Demucs downloads its
model weights (~1 GB) on first run.

```bash
./.venv/bin/python run.py                 # desktop app (pywebview window)
./.venv/bin/python run.py --web           # browser only, prints a localhost URL
./.venv/bin/python run.py --web --port 8791
./.venv/bin/python -m pytest tests -q     # 485 tests (2 known failures, see Known limits)
```

End-to-end proof on a real file, with independent verification of the output:

```bash
./.venv/bin/python scripts/smoke_test.py "/path/to/track.mp3"
./.venv/bin/python scripts/smoke_test.py "/path/to/track.mp3" --json   # machine-readable
```

---

## What v0.1 does

1. **Analyse** — beatgrid, downbeat phase, tempo drift, structural section map.
2. **Separate** — Demucs v4 (`htdemucs`) into drums / bass / other / vocals, on the Apple
   GPU (MPS) where available.
3. **Loop search** — score every window of the drums stem for cleanliness, loopability and
   context fit; return candidates tagged for drum fills.
4. **Arrange** — apply a template to produce a block-by-block plan.
5. **Render** — splice, crossfade, normalise, write `<track> [Extended Mix].aiff`.

### The default template — *Wedding Extended*

| Bars | Block | Source |
|---:|---|---|
| 16 | Drums intro | generated |
| 8 | Bass build | generated |
| 8 | Atmosphere | generated |
| — | Original arrangement, passed through | source |
| bridge ×2 | Breakdown | generated |
| 16 | Instrumental tail | generated |
| 32 | Drums outro (fades over last 8) | generated |

Short runway in, long runway out — how the mix actually gets used. On A$AP Rocky's
"Sundress" (2:38 source) this produces 188 bars = **6:01**.

> Note on "16 breakdown": the locked spec reads *16 breakdown (bridge ×2)*. The template
> implements the parenthetical — the breakdown is the record's bridge repeated twice, so it
> is 16 bars only when the bridge is 8. On a record with a 16-bar bridge it is 32.

Sibling presets: **Club Extended** (32/32 + drop repeats), **Open Format** (16/16, no
breakdown), **Intro Only** (16/0 — leaves the record's own ending alone).

### Three control tiers

Progressive disclosure in one segmented control, never a separate screen:

- **QUICK** — preset cards. The 90 % path.
- **TUNE** — numeric bar-count overrides and sliders, with live "what does 16 bars mean in
  seconds at this tempo" helper math. Re-planning is measured at **0.2–3 ms**, so it runs
  on every keystroke.
- **ARRANGE** — the two-axis timeline. Horizontally, blocks sized by bar count.
  Vertically, four stem lanes showing what is actually sounding. Coral blocks are
  MixStem's work; neutral blocks came off the record untouched.

### Failure states are a feature

Some records genuinely resist this, and MixStem refuses rather than rendering something
that falls apart at a venue. Each refusal is a 409 carrying a named fallback:

- **No drum kit** — if the separated drums sit more than 38 dB under the rest of the mix,
  the record has no kit to loop and MixStem says so. Without this gate the *quietest*
  bars of a near-silent stem score as the "cleanest" loop and the edit ships a silent
  intro. See [Known limits](#known-limits).
- **No clean cycle** — every candidate has vocal/horn/bass bleed at every length tried.
- **Tempo drift** — live-played drums, where a fixed grid slips against the record.
- **Odd-length sections** — a chorus that is not a multiple of 4 bars.

Blocking warnings are enforced at `POST /api/render`, which returns 409 unless the request
carries `force: true`.

---

## Current state — what actually works

Verified on the author's Mac (M1 Pro, macOS 24.6, Demucs `htdemucs` on MPS).

**Tests:** 483 of 485 pass (as of the last snapshot). Nine real records were run end to end through
`scripts/smoke_test.py`, which does not merely check for absence of a crash — it re-opens
the written file and measures it with ffprobe and numpy.

Eight drummed records passed **23/23 checks each**:

| Record | BPM | Bars | Predicted | Actual | Peak | Intro corr (drums / vocals) |
|---|---:|---:|---:|---:|---:|---|
| A$AP Rocky — Sundress | 125.0 | 188 | 360.89 s | 360.891 s | −3.19 dBFS | 0.990 / 0.023 |
| Anderson .Paak — Am I Wrong | 115.0 | 236 | 492.48 s | 492.476 s | −3.31 dBFS | 0.992 / 0.100 |
| Beyoncé — BREAK MY SOUL | 115.0 | 214 | 446.57 s | 446.567 s | −3.59 dBFS | 1.000 / 0.032 |
| Harry Belafonte — Jump In the Line | 115.5 | 171 | 355.48 s | 355.481 s | −2.84 dBFS | 0.992 / 0.129 |
| Elvis Costello — Pump It Up | 139.5 | 178 | 306.34 s | 306.339 s | −2.68 dBFS | 0.986 / 0.065 |
| Arctic Monkeys — I Wanna Be Yours | 135.0 | 175 | 311.16 s | 311.159 s | −1.59 dBFS | 0.995 / 0.069 |
| ABBA — Slipping Through My Fingers | 136.9 | 228 | 399.66 s | 399.664 s | −1.09 dBFS | 0.994 / 0.080 |

A ninth (a-ha, *Take On Me* 2017 Acoustic) was **correctly refused** — its drums stem sits
50.2 dB under the mix, i.e. the arrangement has no kit.

What that table demonstrates:

- **Duration is exact.** Predicted vs. actual agrees to under 4 ms on every record —
  the renderer places blocks on the bar grid rather than accumulating error.
- **The intro really is the record's own drums.** Correlation 0.986–1.000 against the
  drums stem, 0.02–0.13 against vocals. The smoke test includes a *control*: it finds the
  most vocal passed-through block and confirms it scores 0.77–0.81 against the vocals
  stem, proving a low intro score means absence rather than a broken measurement.
- **No clipping anywhere.** Zero full-scale samples; loudness normalised to −14.0 LUFS.
- **No seam clicks.** Worst block boundary peaks at 1.9–2.6× the 99th-percentile
  sample delta, against a >4× threshold for an audible click.

Timings, cold (weights cached, stems not): analyse ≈ 3.8 s, separate ≈ 20 s, loop search
≈ 1.0 s, render ≈ 4.3 s.

**The web layer is exercised, not just booted.** `POST /api/analyse` → poll
`GET /api/job/<id>` → `GET /api/analysis/<id>` → `POST /api/plan` → `POST /api/render` →
`POST /api/preview/splice` → `GET /api/preview/<id>.wav` was driven end to end over HTTP
and produces a real rendered file and five distinct seam-preview clips. The
frontend/backend route contract is enforced by `tests/test_web_contract.py`, and all 26 ES
modules parse and resolve (109 relative imports checked).

---

## Known limits

Honest list. None of these are hidden behind a stub that returns fake data.

1. **Tempo octave on slow records.** The analyzer searches 70–180 BPM, so anything under
   70 BPM is reported at double tempo — ABBA's "Slipping Through My Fingers" (~68 BPM)
   analyses as 136.9. The render is still sample-accurate and click-free because bars
   still align to beats, but a "16-bar" block is then 8 musical bars and a downbeat can
   land on a backbeat. **Audition ballads before trusting the phrasing.**

2. **Splice drift up to ~11 ms.** The renderer nudges each incoming block to the nearest
   real drum transient within ±12 ms. When the record's transient genuinely sits off the
   bar line it reports the distance as `SplicePoint.drift_ms` and flags the seam. On the
   test set 3–8 of 11 seams get flagged, worst 11.5 ms. This is reported, not hidden — and
   the DJ-critical seams (into the drums intro, out of the drums outro) measured 0.5 ms.
   The interior of a nudged block is shifted by that amount relative to the output grid;
   that is a deliberate trade to avoid a flam at the seam.

3. **`GET /api/preview/intro` is not implemented.** The frontend calls it and receives an
   explicit 501 `not_implemented`, which the UI degrades on. It is deliberately *not*
   faked with a splice clip, because playing the wrong audio is worse than playing none.

4. **Seam preview needs the stems.** With `keep_stems` off (the default) the stems are
   deleted after a render, so auditioning a seam afterwards returns 409 `no_stems`. Before
   the render, and with `keep_stems` on, it works.

5. **`HF_SUSTAIN_OK` and `SUB_RATIO_OK` in `loops.py`** were calibrated against full mixes
   rather than real Demucs drum stems (no weights were available when they were set).
   Every other threshold in that module has since been checked against real separations;
   these two are still worth re-tuning.

6. **Two dead-air guard tests fail.** `test_dead_air_guard_*` in `tests/test_render.py`
   fail on the current code. Good first thing to fix.

7. **4/4 only.** `Beatgrid.beats_per_bar` is a fixed property, deliberately, so no template
   can assume a 3/4 capability the pipeline does not have.

8. **ReadySet integration is inert.** `readyset_db_path()` always returns `None` today, so
   MixStem always runs its own analysis. That is the designed fallback, not a bug.

9. **Library integration is read-only.** MixStem can read TagDeck's `library.db`; when the
   drive it points at is not mounted, the UI reports "drive not mounted" rather than failing.

---

## Layout

```
run.py                shim onto mixstem.run:main
mixstem/
  contracts.py        shared dataclasses + Protocols — READ THIS FIRST
  config.py           paths, drive resolution, settings
  db.py               mixstem.db (ours) + library.db (TagDeck's, read-only)
  run.py              launcher (pywebview window / --web)
  audio/
    io.py             decode / resample / write (ffmpeg + soundfile)
    analysis.py       beatgrid + section map
    stems.py          Demucs separation
    loops.py          drum-cycle candidate scoring
    render.py         splice, crossfade, normalise
  arrangement/
    templates.py      the built-in presets
    model.py          plan construction, validation, splice derivation
    builder.py        template + analysis + overrides -> plan
  web/
    app.py            Flask API
    jobs.py           background job runner
    static/, templates/   the frontend (vanilla ES modules, no build step)
scripts/smoke_test.py end-to-end proof with independent measurement
tests/
```

`contracts.py` is the interface every layer speaks. Every dataclass there has a
`to_dict()` returning JSON-safe primitives, and those key names *are* the frontend API.

### One sharp edge

`build_arrangement()` deliberately leaves `Block.loop_from` empty — loop candidates come
from the stems, which the builder never sees. **Any code path that turns an analysis into
a renderable plan must call `arrangement.model.attach_best_loop()`**, or the renderer will
reject the generated blocks. `tests/test_web_contract.py` enforces this.

---

## Storage

**Ephemeral stems, persistent edits.** Stems are an intermediate — 4 stems × 30 K tracks
would be ~600 GB — so they are deleted after each render unless the user opts in to
keeping them. Only the finished edit sticks around.

State lives at `~/Library/Application Support/Groovix/MixStem/`. The per-drive
`mixstem.db` is co-located with TagDeck's `library.db` when a drive is known, otherwise in
the state directory. TagDeck's library is opened `mode=ro` and degrades gracefully to
"drive not mounted".

Output goes to `~/Music/MixStem Edits/` as `<track> [Extended Mix].aiff`. Existing files
are never overwritten; a collision becomes `[Extended Mix 2]`.

---

## Stack

Flask + pywebview, Python 3.13, macOS first. Brand accent coral `#ff7a8c`
(`--accent-mixstem`). Wordmark: stacked MIX / STEM in Bowlby One.

---

## License

MIT. See [LICENSE](LICENSE). Uses [Demucs](https://github.com/facebookresearch/demucs) (MIT) for stem separation. Only run it on music you have the rights to use.
