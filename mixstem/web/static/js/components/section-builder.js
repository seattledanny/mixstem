/**
 * The Custom Section Builder — a slide-in panel on the ARRANGE screen.
 *
 * A DJ hand-builds one section from a track's six separated stems: pick a length
 * in bars, a source region (a detected chorus/verse/bridge, or a bar-precise
 * start), then keep any of the six stems — each with its own level (dB) and pitch
 * offset (±12 semitones) — plus a whole-section key nudge. Preview it, then drop
 * it into the timeline as a dashed "custom" block.
 *
 * WHY a panel and not a tab: the timeline stays visible beside the builder, so
 * you see where the new block lands as you shape it (mockup §5, option B). The
 * builder edits the store's `sectionSpec` — a CustomSectionSpec.to_dict() shape —
 * and every control is a pure function of it; actions.js owns the mutations and
 * the API calls, this module only renders and dispatches.
 *
 * Design system (non-negotiable): var(--…) tokens only, coral MixStem accent,
 * and it reuses the existing steppers/sliders/pills/transport vocabulary. The
 * per-stem identity colours are token aliases (--stem-*), never raw hex.
 */

import { h } from '../core/dom.js';
import * as fmt from '../core/format.js';
import { getState } from '../core/store.js';
import * as audio from '../core/audio.js';
import {
  closeSectionBuilder, updateSectionSpec, updateLayer, resetSectionSpec,
  previewSection, insertSection, auditionSectionSource, prepareSectionStems,
} from '../core/actions.js';

/** Canonical stem order (contracts.STEM_NAMES) — timeline-lane order too. */
const STEMS = [
  { name: 'drums', label: 'Drums' },
  { name: 'bass', label: 'Bass' },
  { name: 'other', label: 'Other', extra6: false },
  { name: 'vocals', label: 'Vocals' },
  { name: 'guitar', label: 'Guitar', extra6: true },
  { name: 'piano', label: 'Piano', extra6: true },
];

/** Static waveform silhouettes — decorative stem identity, not real audio. */
const WAVE = {
  drums:  [90, 30, 60, 30, 95, 30, 55, 35, 80, 30],
  bass:   [70, 72, 40, 75, 70, 38, 72, 70, 42, 74],
  other:  [50, 65, 80, 60, 45, 70, 85, 55, 60, 75],
  vocals: [20, 75, 88, 70, 82, 60, 30, 20, 78, 85],
  guitar: [55, 80, 45, 70, 85, 50, 65, 75, 55, 80],
  piano:  [40, 60, 85, 55, 70, 45, 80, 50, 65, 60],
};

const NAME_PRESETS = ['Chorus', 'Verse', 'Bridge', 'Breakdown'];
const PITCH_LIMIT = 12;
const DB_MIN = -24;
const DB_MAX = 0;
const SRC_TOKEN = 'section:src';
const PREVIEW_TOKEN = 'section:preview';

/* ─── small readouts ─────────────────────────────────────────────────────── */

function pitchText(n) {
  const v = Math.round(Number(n) || 0);
  return `${v > 0 ? '+' : ''}${v} st`;
}

function dbText(layer) {
  if (!layer?.on) return 'off';
  const v = Math.round(Number(layer.level_db) || 0);
  return `${v} dB`;
}

function dbPct(layer) {
  const v = Math.max(DB_MIN, Math.min(DB_MAX, Number(layer?.level_db) || 0));
  return `${((v - DB_MIN) / (DB_MAX - DB_MIN)) * 100}%`;
}

/** Does the status report guitar+piano actually on disk (not just a 6-stem model)? */
function hasSixStems(status) {
  if (!status) return false;
  if (typeof status.has_six === 'boolean') return status.has_six;
  return !!status.six_stem;
}

/* ─── reusable controls ──────────────────────────────────────────────────── */

/**
 * A ± stepper. `onStep(delta)` is called with -step / +step; the caller clamps
 * and writes the store, so the control stays stateless.
 */
function stepper(value, unit, { onDown, onUp, step = 1, disabled = false } = {}) {
  return h('div.sb-stepper', { class: disabled ? 'is-disabled' : null }, [
    h('button', {
      type: 'button', 'aria-label': `−${step}`, disabled,
      on: { click: onDown },
    }, '−'),
    h('span.val', null, String(value)),
    unit ? h('span.unit', null, unit) : null,
    h('button', {
      type: 'button', 'aria-label': `+${step}`, disabled,
      on: { click: onUp },
    }, '＋'),
  ]);
}

/** A compact pitch stepper (±12 st) with a warm readout when shifted. */
function pitchStepper(value, onChange, { label = null } = {}) {
  const v = Math.round(Number(value) || 0);
  const set = (next) => onChange(Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, next)));
  return h('div.sb-pitchwrap', null, [
    label ? h('span.sb-pitch-head', null, label) : null,
    h('div.sb-pitch', null, [
      h('button', { type: 'button', 'aria-label': 'Pitch down', on: { click: () => set(v - 1) } }, '−'),
      h('span', { class: `pv${v !== 0 ? ' shift' : ''}` }, pitchText(v)),
      h('button', { type: 'button', 'aria-label': 'Pitch up', on: { click: () => set(v + 1) } }, '＋'),
    ]),
  ]);
}

/* ─── panel sections ─────────────────────────────────────────────────────── */

function head(state) {
  const st = state.stemsStatus;
  let statusClass = 'is-wait';
  let statusText = 'Checking stems…';
  if (st) {
    const hasSix = hasSixStems(st);
    if (st.ready && hasSix) { statusClass = 'is-ready'; statusText = `${st.count || 6} stems ready ✓`; }
    else if (st.ready) { statusClass = 'is-partial'; statusText = `${st.count || 4} stems · guitar/piano off`; }
    else { statusClass = 'is-wait'; statusText = st.message || 'Six stems not separated yet'; }
  }
  return h('div.sb-head', null, [
    h('h3', null, 'New custom section'),
    h('span', { class: `sb-status ${statusClass}` }, statusText),
    h('div.topbar-spacer'),
    h('button.btn.btn-ghost.btn-sm', {
      type: 'button', title: 'Close the builder', on: { click: closeSectionBuilder },
    }, '✕ Cancel'),
  ]);
}

function lengthAndType(spec) {
  const len = spec.length_bars || 8;
  const isCustom = !NAME_PRESETS.includes(spec.name);

  const pills = NAME_PRESETS.map((name) => h('button.sb-pill', {
    type: 'button',
    'aria-selected': spec.name === name ? 'true' : 'false',
    on: { click: () => updateSectionSpec({ name }) },
  }, name));
  pills.push(h('button.sb-pill', {
    type: 'button',
    'aria-selected': isCustom ? 'true' : 'false',
    on: { click: () => updateSectionSpec({ name: isCustom ? spec.name : '' }) },
  }, 'Custom…'));

  return h('div.sb-controls', null, [
    h('div.sb-brow', null, [
      h('span.sb-brow-label', null, 'Length'),
      stepper(len, 'bars', {
        step: 4,
        onDown: () => updateSectionSpec({ length_bars: Math.max(1, len - 4) }),
        onUp: () => updateSectionSpec({ length_bars: len + 4 }),
      }),
    ]),
    h('div.sb-brow', { style: { flex: '1', minWidth: 'calc(var(--space-48) * 4)' } }, [
      h('span.sb-brow-label', null, 'Name / type'),
      h('div.sb-pill-row', null, pills),
      isCustom ? h('div.field', { style: { marginTop: 'var(--space-8)' } }, [
        h('div.input', null, [
          h('input', {
            type: 'text', value: spec.name || '', placeholder: 'Section name',
            'aria-label': 'Custom section name',
            on: { input: (e) => updateSectionSpec({ name: e.target.value }) },
          }),
        ]),
      ]) : null,
    ]),
  ]);
}

function sourceNav(state, spec) {
  const sources = state.sectionSources || [];
  const selected = sources.find((s) => s.start_bar === spec.src_start_bar) || null;

  let body;
  if (state.sectionSourcesLoading) {
    body = h('div.sb-src-loading', null, [h('span.spinner'), ' Reading the song…']);
  } else if (state.sectionSourcesError) {
    body = h('div.sb-src-empty', null, state.sectionSourcesError);
  } else if (!sources.length) {
    body = h('div.sb-src-empty', null, 'No sections detected — set a start bar below.');
  } else {
    body = h('div.sb-src-sections', null, sources.map((s) => {
      const isSel = s.start_bar === spec.src_start_bar;
      const label = s.name || (s.label ? s.label[0].toUpperCase() + s.label.slice(1) : `Bar ${s.start_bar}`);
      return h('button.sb-src-sec', {
        type: 'button',
        'aria-selected': isSel ? 'true' : 'false',
        style: { flex: String(Math.max(2, s.length_bars || 4)) },
        title: `${label} · bars ${s.start_bar}–${s.end_bar} · ${fmt.clockMs(s.start_sec)}`,
        on: { click: () => updateSectionSpec({ src_start_bar: s.start_bar, source_label: s.label ?? null }) },
      }, label);
    }));
  }

  const auditioning = audio.playingToken() === SRC_TOKEN;
  const startBar = spec.src_start_bar || 0;
  const subText = selected
    ? `${selected.name || selected.label || 'Region'} · bars ${selected.start_bar}–${selected.end_bar} · `
      + `${fmt.clockMs(selected.start_sec)}–${fmt.clockMs(selected.end_sec)} · `
      + `${selected.length_bars} bars available → using first ${Math.min(selected.length_bars, spec.length_bars)}`
    : `Start at bar ${startBar} · ${spec.length_bars} bars`;

  return h('div.sb-brow', null, [
    h('span.sb-brow-label', null, 'Pull from · navigate the song'),
    h('div.sb-srcnav', null, [
      body,
      h('div.sb-src-sub', null, [
        h('button.sb-play', {
          type: 'button',
          class: auditioning ? 'is-on' : null,
          title: 'Audition this region from the record',
          on: { click: auditionSectionSource },
        }, auditioning ? '❚❚' : '▶'),
        h('div.sb-startbar', null, [
          h('span.sb-startbar-label', null, 'Start bar'),
          stepper(startBar, null, {
            onDown: () => updateSectionSpec({ src_start_bar: Math.max(0, startBar - 1) }),
            onUp: () => updateSectionSpec({ src_start_bar: startBar + 1 }),
          }),
        ]),
        h('span.sb-src-text', null, subText),
      ]),
    ]),
  ]);
}

function layerRow(spec, stemMeta, { locked }) {
  const { name, label, extra6 } = stemMeta;
  const layer = spec.layers?.[name] || { on: false, level_db: 0, pitch_st: 0 };
  const off = !layer.on;
  const missing = locked && extra6;   // guitar/piano unavailable on a 4-stem track

  const wave = h('div.sb-lwave', { 'aria-hidden': 'true' },
    (WAVE[name] || []).map((hgt) => h('i', { style: { height: `${hgt}%` } })));

  const slider = h('div.sb-lvl', null, [
    h('input', {
      type: 'range', class: 'slider', min: String(DB_MIN), max: String(DB_MAX), step: '1',
      value: String(Math.max(DB_MIN, Math.min(DB_MAX, Number(layer.level_db) || 0))),
      disabled: off || missing,
      'aria-label': `${label} level in dB`,
      style: { '--slider-pct': dbPct(layer) },
      on: {
        // Update the fill + readout live (the app defers repaints while an input
        // is focused, so the store write below won't rebuild the row mid-drag).
        input: (e) => {
          const v = Number(e.target.value);
          e.target.style.setProperty('--slider-pct', `${((v - DB_MIN) / (DB_MAX - DB_MIN)) * 100}%`);
          const readout = e.target.closest('.sb-layer')?.querySelector('.sb-db');
          if (readout) readout.textContent = `${Math.round(v)} dB`;
          updateLayer(name, { level_db: v });
        },
      },
    }),
    h('span.sb-db', null, dbText(layer)),
  ]);

  return h('div.sb-layer', {
    'data-stem': name,
    class: `${off ? 'off' : ''}${missing ? ' missing' : ''}`.trim() || null,
    title: missing ? 'This stem needs a 6-stem separation' : null,
  }, [
    h('button.sb-toggle', {
      type: 'button', disabled: missing,
      'aria-pressed': off ? 'false' : 'true', 'aria-label': `Toggle ${label}`,
      on: { click: () => updateLayer(name, { on: off }) },
    }, off ? '' : '✓'),
    h('span.sb-lname', null, [label, extra6 ? h('span.sb-tag6', null, '6') : null]),
    wave,
    slider,
    pitchStepper(layer.pitch_st, (v) => updateLayer(name, { pitch_st: v })),
  ]);
}

function foot(state, spec) {
  const previewing = audio.playingToken() === PREVIEW_TOKEN;
  const pending = state.sectionPreviewPending;
  const inserting = state.sectionInserting;
  const kept = STEMS.filter((s) => spec.layers?.[s.name]?.on).length;
  const ready = !!state.stemsStatus?.ready;
  const canPreview = kept > 0 && !inserting;
  const canAdd = kept > 0 && ready && !inserting && !pending;

  const pitchedVocals = Number(spec.layers?.vocals?.pitch_st) || 0;
  const nudge = Number(spec.section_pitch_st) || 0;
  const noteBits = [];
  if (pitchedVocals) noteBits.push(['vocals ', h('b', { style: { color: 'var(--warm)' } }, pitchText(pitchedVocals))]);
  if (nudge) noteBits.push(['key ', h('b', { style: { color: 'var(--warm)' } }, pitchText(nudge))]);

  const playGlyph = pending ? h('span.spinner') : (previewing ? '❚❚' : '▶');

  return h('div.sb-foot', null, [
    h('button.tbtn.primary', {
      type: 'button', disabled: !canPreview,
      title: ready ? 'Preview this section' : 'Prepare stems, then preview',
      on: { click: previewSection },
    }, playGlyph),
    h('span.tmono', null, [
      'Preview · ', h('b', { style: { color: 'var(--text)' } }, spec.name || 'Custom'),
      ` · ${spec.length_bars} bars`,
      state.sectionPreview?.durationSec ? ` · ${fmt.secs(state.sectionPreview.durationSec)}` : '',
      ...noteBits.flatMap((bits) => [' · ', ...bits]),
    ]),
    h('div.topbar-spacer'),
    h('button.btn.btn-ghost.btn-sm', {
      type: 'button', on: { click: resetSectionSpec },
    }, 'Reset'),
    h('button.btn.btn-primary', {
      type: 'button', disabled: !canAdd,
      title: ready ? null : 'Separate the 6 stems first',
      on: { click: insertSection },
    }, inserting ? [h('span.spinner'), ' Adding…'] : '＋ Add to arrangement'),
  ]);
}

/** The "stems not ready" prepare strip — only while a 6-stem separation is owed. */
function prepareStrip(state) {
  const st = state.stemsStatus;
  if (!st || st.ready) return null;
  const working = state.stemsPreparing || st.preparing
    || /separat|download|prepar/i.test(st.message || '');
  const progress = Number(st.progress);
  const pct = Number.isFinite(progress) && progress > 0 && progress <= 1
    ? ` · ${Math.round(progress * 100)}%` : '';
  return h('div.sb-prepare', null, [
    working ? h('span.spinner') : null,
    h('span', null, (st.message || 'The six stems need separating — this can take a minute the first time.') + pct),
    h('div.topbar-spacer'),
    working ? null : h('button.btn.btn-secondary.btn-sm', {
      type: 'button', on: { click: prepareSectionStems },
    }, 'Prepare 6 stems'),
  ]);
}

/**
 * The slide-in panel. Reads the working spec straight from the store, so any
 * action mutation repaints it in place.
 *
 * @returns {HTMLElement|null}
 */
export function sectionBuilder() {
  const state = getState();
  if (!state.sectionPanelOpen) return null;
  const spec = state.sectionSpec;
  if (!spec) return null;

  // guitar/piano are only editable when the track actually has six stems on disk.
  const locked = !!state.stemsStatus && !hasSixStems(state.stemsStatus);

  return h('aside.section-panel', { 'aria-label': 'Custom section builder' }, [
    head(state),
    prepareStrip(state),
    h('div.sb-body', null, [
      lengthAndType(spec),
      sourceNav(state, spec),
      h('div.sb-brow', null, [
        h('span.sb-brow-label', null, 'Layers · keep · level · pitch (semitones)'),
        h('div.sb-layers', null, STEMS.map((s) => layerRow(spec, s, { locked }))),
      ]),
      h('div.sb-brow.sb-nudge', null, [
        h('span.sb-brow-label', null, 'Whole-section key nudge'),
        pitchStepper(spec.section_pitch_st, (v) => updateSectionSpec({ section_pitch_st: v })),
      ]),
      state.sectionError ? h('div.sb-error', null, state.sectionError) : null,
    ]),
    foot(state, spec),
  ]);
}
