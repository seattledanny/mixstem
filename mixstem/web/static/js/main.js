/**
 * MixStem — application entry point.
 *
 * Boots from GET /api/state, wires the chrome, then re-renders the active view
 * on every store change. The whole app is one synchronous render pass over
 * plain data: there is no diffing, because the largest surface (the ARRANGE
 * timeline) is a few hundred nodes and rebuilding it costs less than a frame.
 *
 * The one exception is inline editing — an <input> the user is typing in must
 * not be replaced underneath them, which is why bar-count commits are debounced
 * through the store and the input restores itself before the re-plan lands.
 */

import { render, setHidden, $, $$ } from './core/dom.js';
import { getState, subscribe, isBlocked, activeWarnings } from './core/store.js';
import { boot, setView, loadTrackPath, recordTap } from './core/actions.js';
import { stopRedrumTransport } from './components/redrum.js';
import { installDropTarget, resolveFilePath } from './core/files.js';
import { queuePoller } from './core/jobs.js';
import * as audio from './core/audio.js';
import { initPlayhead } from './core/playhead.js';
import * as fmt from './core/format.js';
import { editView } from './screens/edit.js';
import { queueView } from './screens/queue.js';
import { presetsView, ensurePresetsLoaded } from './screens/presets.js';
import { tempoChipText } from './components/trackcard.js';
import { openSettings } from './components/settings.js';
import { toastError } from './components/toast.js';

const VIEWS = {
  edit: { host: null, build: editView },
  queue: { host: null, build: queueView },
  presets: { host: null, build: presetsView },
};

let lastView = null;

function mount() {
  VIEWS.edit.host = $('#view-edit');
  VIEWS.queue.host = $('#view-queue');
  VIEWS.presets.host = $('#view-presets');

  // View tabs
  $$('#view-tabs button').forEach((button) => {
    button.addEventListener('click', () => setView(button.dataset.view));
  });

  $('#settings-btn').addEventListener('click', openSettings);

  // Whole-window drag and drop. The dropzone is only visible in the empty
  // state, but dropping a second track must work from any screen.
  installDropTarget($('#drop-overlay'), async (file) => {
    try {
      const path = await resolveFilePath(file);
      loadTrackPath(path);
    } catch (err) {
      toastError(err.message || 'That file could not be read.');
    }
  });

  // Space bar records a beat while the DJ is tapping the grid; Esc stops any
  // preview and silences the drum-machine loop. Both must work from anywhere.
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      if (audio.playingToken()) audio.stop();
      stopRedrumTransport();
      return;
    }
    // Only hijack Space for tapping, and only when not typing into a control —
    // otherwise Space belongs to the focused input/button.
    if ((event.key === ' ' || event.code === 'Space') && getState().tapSession) {
      const el = document.activeElement;
      const typing = el && /^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName);
      if (typing) return;
      event.preventDefault();     // no page scroll, no button re-trigger
      if (!event.repeat) recordTap();
    }
  });

  // Repaint when playback starts/stops so play buttons stay truthful — but NOT
  // on position ticks (~4/s): the playhead is animated off the audio element by
  // playhead.js, and repainting the whole view four times a second would fight
  // it and thrash focus.
  audio.onAudio((event) => { if (event?.type !== 'time') paint(); });
  initPlayhead();

  // Flush any repaint that was held back while an input had focus.
  document.addEventListener('focusout', () => {
    if (!deferredRepaint) return;
    deferredRepaint = false;
    // Next tick: the commit handlers ('change', inline blur) run first, so the
    // repaint reflects the value the user just entered rather than the old one.
    setTimeout(paint, 0);
  });

  // Safety net: if the track is unloaded (or re-drum is force-closed) while the
  // synth loop is running, silence it — the panel is the only visible control for it.
  subscribe((s) => { if (!s.trackPath) stopRedrumTransport(); });

  subscribe(paint);
  paint();
  boot();
}

/**
 * True while the user is typing inside this view.
 *
 * WHY the guard exists: the queue poller writes to the store every 1.4 s, and a
 * store write repaints the active view. Without this, typing "32" into a TUNE
 * field or a timeline bar count gets the input replaced mid-keystroke — value
 * reset, focus lost. The repaint is deferred to the next focusout instead.
 */
function isEditing(host) {
  const active = document.activeElement;
  return !!active && host.contains(active) && /^(INPUT|SELECT|TEXTAREA)$/.test(active.tagName);
}

let deferredRepaint = false;

function paint() {
  const state = getState();

  for (const [name, view] of Object.entries(VIEWS)) {
    const active = state.view === name;
    setHidden(view.host, !active);
    if (!active) continue;
    if (isEditing(view.host)) { deferredRepaint = true; continue; }
    render(view.host, view.build());
  }

  $$('#view-tabs button').forEach((button) => {
    button.setAttribute('aria-selected', button.dataset.view === state.view ? 'true' : 'false');
  });

  if (state.view === 'presets' && lastView !== 'presets') {
    ensurePresetsLoaded().then(paint).catch(() => {});
  }
  lastView = state.view;

  paintDriveChip(state);
}

/**
 * The topbar chip is the app's one always-visible status line, so it reports
 * whatever is most urgent: a blocking issue, then live work, then the drive.
 */
function paintDriveChip(state) {
  const chip = $('#drive-chip');
  if (!chip) return;
  const dot = chip.querySelector('.dot');
  const text = chip.querySelector('.chip-text');

  const set = (tone, label, pulse = false) => {
    dot.className = `dot ${tone}${pulse ? ' pulse' : ''}`;
    text.textContent = label;
  };

  if (state.bootError) return set('rose', 'Engine offline');

  const running = (state.jobs || []).filter((j) => !j.is_terminal);
  const blocking = state.phase === 'ready' && isBlocked();

  if (blocking) {
    const issues = activeWarnings().filter((w) => w.severity === 'error').length;
    return set('rose', `${issues} issue${issues === 1 ? '' : 's'}`);
  }

  if (state.phase === 'analysing') {
    return set('warm', state.analyzeJob?.state === 'separating' ? 'Separating stems…' : 'Analysing…', true);
  }

  if (running.length) {
    const total = (state.jobs || []).length;
    const doneCount = total - running.length;
    const etaSum = running
      .map((j) => j.eta_sec)
      .filter((v) => typeof v === 'number' && isFinite(v))
      .reduce((a, b) => a + b, 0);
    const etaText = etaSum ? ` · ${fmt.eta(etaSum)} left` : '';
    return set('warm', `${doneCount} of ${total}${etaText}`, true);
  }

  if (state.phase === 'ready') {
    const grid = state.analysis?.beatgrid;
    return set('green', state.tier === 'tune' && grid ? tempoChipText(grid) : 'Analysis complete');
  }

  const drive = state.drive || {};
  if (drive.mounted) {
    return set('green', `${drive.name || 'Library'} · ${fmt.count(drive.track_count)} tracks`, true);
  }
  return set('faint', drive.name ? `${drive.name} not mounted` : 'No drive mounted');
}

// pywebview injects window.pywebview asynchronously; nothing here depends on it
// at boot (files.js probes for it lazily), so DOM-ready is the only gate.
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', mount, { once: true });
} else {
  mount();
}

window.addEventListener('beforeunload', () => {
  audio.stop();
  queuePoller.stop();
});
