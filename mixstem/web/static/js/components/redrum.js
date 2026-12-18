/**
 * Re-drum panel — a step-sequenced kit laid over (or into) the edit, now with a
 * standard drum-machine front end: lock the grid by tapping the space bar, then
 * program a groove and hit Play to audition it in the browser — the pattern loops
 * through a synth kit while a playhead sweeps the grid, lighting each step it hits.
 *
 * Three layers, kept apart:
 *   • state.redrum[0]  — the pattern/kit/mode/level spec (mutated only via actions.js)
 *   • state.tapSession — the live space-bar tap-tempo run (actions.js)
 *   • the transport    — a Web Audio loop (core/drum-synth.js). It voices the SAME
 *                        spec the grid draws, so what you hear is what will render.
 *
 * The audition is a preview only: the programmed pattern still rides along on the
 * next "Render edit" (renderOptions() → /api/render), where the engine's own kit
 * voices it grid-locked onto the blocks it targets. The transport just lets a DJ
 * hear and SEE the groove first.
 *
 * Kept deliberately binary (a step is on or off) — a DJ reads a groove faster off a
 * lit/unlit grid than off 128 velocity shades, and the engine's own kit gives the hit
 * its dynamics.
 */

import { h } from '../core/dom.js';
import { getState, set, redrumSpec, redrumHasHits, trackBpm } from '../core/store.js';
import { createTransport, playVoice } from '../core/drum-synth.js';
import {
  REDRUM_ROWS,
  toggleRedrumPanel,
  redrumToggleStep,
  redrumPatch,
  redrumToggleTarget,
  redrumClearGrid,
  redrumLoadPreset,
  startTapAlong,
  recordTap,
  resetTaps,
  cancelTapAlong,
  applyTaps,
  tapBpm,
} from '../core/actions.js';

const ROW_LABEL = {
  kick: 'Kick',
  snare: 'Snare',
  clap: 'Clap',
  hat: 'Hat',
  eight08: '808',
};

const KITS = ['808', '909', 'acoustic'];
const PRESETS = [
  ['four_on_floor', 'Four-on-floor'],
  ['boom_bap', 'Boom bap'],
  ['trap', 'Trap'],
];

/* ─── The in-browser transport (one lazily-built instance) ─────────────────── */

let transport = null;

/** Move the visual playhead to `step` (−1 clears it), flashing lit cells it lands on. */
function highlightStep(step) {
  const grid = document.querySelector('.rd-grid');
  if (!grid) return;
  grid.querySelectorAll('.rd-step.playhead').forEach((el) => el.classList.remove('playhead'));
  if (step < 0) return;
  grid.querySelectorAll(`.rd-step[data-step="${step}"]`).forEach((el) => {
    el.classList.add('playhead');
    if (el.classList.contains('on')) {
      el.classList.add('fire');
      setTimeout(() => el.classList.remove('fire'), 90);
    }
  });
}

/** Build the transport on first use; every getter reads live state, so tempo/pattern
 *  edits made mid-loop take effect on the next step with no rebuild. */
function ensureTransport() {
  if (transport) return transport;
  transport = createTransport({
    getPattern: () => redrumSpec()?.pattern || {},
    getRows: () => REDRUM_ROWS,
    getBpm: () => trackBpm() || 120,
    getStepsPerBar: () => redrumSpec()?.steps_per_bar || 16,
    getLevelDb: () => redrumSpec()?.level_db || 0,
    onStep: highlightStep,
  });
  return transport;
}

function togglePlay() {
  const t = ensureTransport();
  if (t.isPlaying()) {
    t.stop();
    set({ redrumPlaying: false });
  } else {
    t.start();
    set({ redrumPlaying: true });
  }
}

/** Stop the loop and clear the flag. Idempotent — safe to call on unload/collapse. */
export function stopRedrumTransport() {
  if (transport && transport.isPlaying()) transport.stop();
  if (getState().redrumPlaying) set({ redrumPlaying: false });
}

/* ─── Sub-views ─────────────────────────────────────────────────────────────*/

/** Segmented control: one button per option, accent on the selected one. */
function seg(options, value, onPick, { ariaLabel } = {}) {
  return h('div.seg', { role: 'group', 'aria-label': ariaLabel || null },
    options.map(([val, label]) => h('button', {
      type: 'button',
      'aria-selected': String(val === value),
      on: { click: () => onPick(val) },
    }, label)));
}

function summary(spec) {
  if (!redrumHasHits(spec)) return 'off';
  const hits = Object.values(spec.pattern).reduce(
    (n, row) => n + row.filter((v) => v > 0).length, 0);
  const scope = spec.targets.length ? spec.targets.join(', ') : 'all blocks';
  return `${spec.kit} · ${spec.mode} · ${scope} · ${hits} hits`;
}

/**
 * Beat-lock strip: shows the current grid and lets the DJ tap a new one. Tapping the
 * space bar on the playing track's beat is the canonical fix for a track the detector
 * folded to half/double time — the taps ARE the answer (see analysis.beatgrid_from_taps).
 */
function beatLock(state) {
  const bg = state.analysis?.beatgrid;
  const session = state.tapSession;

  if (!session) {
    const readout = bg
      ? `${bg.bpm.toFixed(1)} BPM · ${bg.source === 'manual'
        ? 'locked to your taps'
        : `detected${bg.confidence < 0.5 ? ' · low confidence' : ''}`}`
      : 'no grid yet';
    return h('div.rd-beatlock', null, [
      h('span.rd-browlabel', null, 'Beat grid'),
      h('span.rd-grid-readout.mono-meta', null, readout),
      h('div.topbar-spacer'),
      h('button.btn.btn-ghost.btn-sm', {
        type: 'button',
        title: 'Play the track and tap the space bar on the beat to lock the grid',
        on: { click: startTapAlong },
      }, 'Tap tempo'),
    ]);
  }

  const live = tapBpm(session.taps);
  const n = session.taps.length;
  return h('div.rd-beatlock.tapping', null, [
    h('div.rd-taphead', null, [
      h('div.rd-tapreadout', null, [
        h('span.rd-tapbpm', null, live ? live.toFixed(1) : '– –'),
        h('span.rd-tapunit.mono-meta', null, 'BPM'),
      ]),
      h('span.rd-tapcount.mono-meta', null, `${n} tap${n === 1 ? '' : 's'}`),
    ]),
    h('button.rd-tappad', {
      type: 'button',
      'aria-label': 'Tap the beat',
      on: { click: recordTap },
    }, [h('span.rd-tappad-key', null, 'SPACE'), h('span.rd-tappad-sub', null, 'tap the beat')]),
    h('div.rd-taphint.helper', null,
      'Play is on — hit the space bar (or this pad) on every beat. The first tap is beat 1.'),
    h('div.rd-tapbtns', null, [
      h('button.btn.btn-primary.btn-sm', {
        type: 'button', disabled: n < 2, on: { click: applyTaps },
      }, 'Lock grid'),
      h('button.btn.btn-ghost.btn-sm', { type: 'button', on: { click: resetTaps } }, 'Reset'),
      h('button.btn.btn-ghost.btn-sm', { type: 'button', on: { click: cancelTapAlong } }, 'Cancel'),
    ]),
  ]);
}

function transportBar(state) {
  const bpm = trackBpm();
  const playing = state.redrumPlaying;
  const has = redrumHasHits();
  return h('div.rd-transport', null, [
    h('button', {
      type: 'button',
      class: `rd-play${playing ? ' on' : ''}`,
      'aria-pressed': String(playing),
      disabled: !has,
      title: has ? 'Loop the pattern with the synth kit' : 'Program a hit or two first',
      on: { click: togglePlay },
    }, [h('span.rd-play-ico', null, playing ? '■' : '▶'), playing ? 'Stop' : 'Play']),
    h('span.rd-transport-meta.mono-meta', null,
      bpm
        ? `loops at ${bpm.toFixed(1)} BPM`
        : 'loops at 120 BPM · tap a grid to match the track'),
  ]);
}

function grid(spec) {
  return h('div.rd-grid', null, REDRUM_ROWS.map((row) => {
    const steps = spec.pattern[row] || [];
    return h('div.rd-row', null, [
      // Clicking a row label auditions that voice, so you know what you're placing.
      h('button.rd-rowlabel', {
        type: 'button',
        title: `Hear the ${ROW_LABEL[row] || row}`,
        on: { click: () => playVoice(row, { level_db: spec.level_db || 0 }) },
      }, ROW_LABEL[row] || row),
      h('div.rd-steps', null, steps.map((vel, i) => h('button', {
        type: 'button',
        class: `rd-step${vel > 0 ? ' on' : ''}${i % 4 === 0 ? ' beat' : ''}`,
        dataset: { step: String(i) },
        'aria-label': `${ROW_LABEL[row] || row} step ${i + 1}`,
        'aria-pressed': String(vel > 0),
        on: { click: () => redrumToggleStep(row, i) },
      }))),
    ]);
  }));
}

function targets(spec, plan) {
  const blocks = plan?.blocks || [];
  if (!blocks.length) {
    return h('div.helper', null, 'Load a track to target its sections.');
  }
  // De-dupe repeated names (two "Hook" blocks target as one token).
  const names = [...new Set(blocks.map((b) => b.name))];
  const all = spec.targets.length === 0;
  return h('div.rd-targets', null, [
    h('button', {
      type: 'button',
      class: `rd-chip rd-chip-all${all ? ' on' : ''}`,
      title: 'Apply to every block',
      on: { click: () => redrumPatch({ targets: [] }) },
    }, 'All blocks'),
    ...names.map((name) => h('button', {
      type: 'button',
      class: `rd-chip${spec.targets.includes(name) ? ' on' : ''}`,
      on: { click: () => redrumToggleTarget(name) },
    }, name)),
  ]);
}

/** Collapsing or losing the track must silence the loop — the panel is the only UI for it. */
function onToggleHeader() {
  if (getState().redrumOpen) {
    stopRedrumTransport();
    if (getState().tapSession) cancelTapAlong();
  }
  toggleRedrumPanel();
}

export function redrumPanel() {
  const state = getState();
  if (!state.plan) {                              // nothing to re-drum yet
    stopRedrumTransport();
    return null;
  }

  const open = state.redrumOpen;
  const spec = redrumSpec();

  const header = h('button.rd-header', {
    type: 'button',
    'aria-expanded': String(open),
    on: { click: onToggleHeader },
  }, [
    h('span.rd-caret', null, open ? '▾' : '▸'),
    h('span.rd-title', null, 'Re-drum'),
    h('span.rd-summary.mono-meta', null, spec ? summary(spec) : 'add a beat'),
  ]);

  if (!open || !spec) return h('section.redrum', null, [header]);

  const modeHelp = spec.mode === 'replace'
    ? 'Replace — mute each block’s own drums and put this pattern in their place.'
    : 'Layer — mix this pattern over each block’s existing groove.';

  return h('section.redrum.open', null, [
    header,
    h('div.rd-body', null, [
      beatLock(state),

      h('div.rd-controls', null, [
        h('div.field', null, [
          h('label', null, 'Kit'),
          seg(KITS.map((k) => [k, k]), spec.kit, (k) => redrumPatch({ kit: k }),
            { ariaLabel: 'Kit' }),
        ]),
        h('div.field', null, [
          h('label', null, 'Mode'),
          seg([['layer', 'Layer'], ['replace', 'Replace']], spec.mode,
            (m) => redrumPatch({ mode: m }), { ariaLabel: 'Mode' }),
        ]),
        h('div.field.rd-level', null, [
          h('label', null, ['Level ', h('span.mono-meta', null, `${spec.level_db > 0 ? '+' : ''}${spec.level_db} dB`)]),
          h('input', {
            type: 'range', min: '-12', max: '12', step: '1',
            value: String(spec.level_db),
            'aria-label': 'Re-drum level in decibels',
            on: {
              input: (e) => {
                const db = Number(e.target.value);
                if (transport) transport.setLevel(db);   // hear the trim while looping
                redrumPatch({ level_db: db });
              },
            },
          }),
        ]),
      ]),
      h('div.helper.rd-modehelp', null, modeHelp),

      h('div.rd-brow', null, [
        h('span.rd-browlabel', null, 'Apply to'),
        targets(spec, state.plan),
      ]),

      transportBar(state),
      grid(spec),

      h('div.rd-foot', null, [
        h('span.rd-browlabel', null, 'Starter grooves'),
        ...PRESETS.map(([id, label]) => h('button.btn.btn-ghost.btn-sm', {
          type: 'button', on: { click: () => redrumLoadPreset(id) },
        }, label)),
        h('div.topbar-spacer'),
        h('button.btn.btn-ghost.btn-sm', {
          type: 'button',
          disabled: !redrumHasHits(spec),
          on: { click: redrumClearGrid },
        }, 'Clear'),
      ]),
      h('div.helper', null, 'Play auditions the groove here; it also renders on the next Render edit.'),
    ]),
  ]);
}
