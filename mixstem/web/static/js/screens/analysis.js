/**
 * Screen 2 — analysis.
 *
 * Stem separation is the bottleneck (~30–60 s on CPU). MASTER-SPEC §11: known
 * total → progress bar, never a bare spinner. The step table exists so the wait
 * reads as work rather than a hang, and so a step that ReadySet already did
 * shows as *reused* instead of pretending to run.
 *
 * `Job.progress` is whole-job 0–1 (the runner owns the stage→job mapping), so
 * this screen never tries to weight stages itself.
 */

import { h } from '../core/dom.js';
import * as fmt from '../core/format.js';
import { getState } from '../core/store.js';
import { stepRows } from '../core/jobs.js';
import { unloadTrack } from '../core/actions.js';
import { trackCard } from '../components/trackcard.js';

const STEP_CLASS = {
  done: 'done',
  reused: 'done',
  running: 'run',
  queued: 'queued',
  failed: 'err',
};

const STEP_LABEL = {
  done: 'Done',
  reused: 'Reused',
  running: 'Running',
  queued: 'Queued',
  failed: 'Failed',
};

export function analysisScreen() {
  const state = getState();
  const job = state.analyzeJob;
  const progress = job?.progress;
  const known = typeof progress === 'number' && isFinite(progress);
  const rows = stepRows(job);
  const etaText = fmt.eta(job?.eta_sec);

  return [
    trackCard({
      track: state.track,
      beatgrid: state.analysis?.beatgrid,
      subtitle: state.track?.artist || state.trackPath,
    }),

    h('div.row.between.baseline', { style: { marginTop: 'var(--space-24)', marginBottom: 'var(--space-8)' } }, [
      h('span.eyebrow', null, stageHeadline(job, state.phaseMessage)),
      etaText ? h('span.cell-time', null, `${etaText} remaining`) : null,
    ]),

    h('div.prog', { class: known ? null : 'indeterminate', role: 'progressbar' },
      h('i', { style: { width: known ? `${Math.round(progress * 100)}%` : null } })),

    rows.length
      ? h('table.spec', { style: { marginTop: 'var(--space-24)' } }, [
          h('thead', null, h('tr', null, [
            h('th.col-step', null, 'Step'),
            h('th.col-state', null, 'State'),
            h('th', null, 'Detail'),
          ])),
          h('tbody', null, rows.map((row) => h('tr', null, [
            h('td', null, row.label),
            h('td', null, h('span', { class: `qstat ${STEP_CLASS[row.state] || 'queued'}` }, STEP_LABEL[row.state] || row.state)),
            h('td', null, row.detail || ''),
          ]))),
        ])
      : null,

    h('div.actionbar', null, [
      h('button.btn.btn-ghost', { type: 'button', on: { click: unloadTrack } }, 'Cancel'),
    ]),
  ];
}

function stageHeadline(job, fallbackMessage) {
  if (!job) return fallbackMessage || 'Starting…';
  switch (job.state) {
    case 'queued': return 'Waiting for a free worker';
    case 'analysing': return 'Reading the beatgrid';
    case 'separating': return job.message || 'Separating stems';
    case 'arranging': return 'Scanning for loop candidates';
    case 'rendering': return 'Rendering';
    default: return job.message || fallbackMessage || 'Working';
  }
}

/**
 * Screen 1.5 — the brief moment between "file chosen" and "job accepted".
 * Under 5 s with no real total, so §11 says spinner + status text.
 */
export function loadingScreen() {
  const state = getState();
  return h('div.empty', null, [
    h('div', { style: { marginBottom: 'var(--space-16)' } }, h('span.spinner')),
    h('h3', null, 'Opening the record'),
    h('p', null, state.phaseMessage || fmt.basename(state.trackPath || '')),
  ]);
}
