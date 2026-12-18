/**
 * Screen 6 — the render queue.
 *
 * Rows follow the §14 capsule pattern: 44 px tall, --radius-lg, 6 px gap,
 * accent outline-ring on select. Stem separation is serialised server-side (it
 * saturates the CPU); everything downstream pipelines — this screen just
 * reports what the runner says.
 *
 * Estimates come from `Job.eta_sec` and are rendered ONLY when the runner sent
 * a number. A lying progress bar is worse than none, so a job with no ETA shows
 * an em-dash rather than a guess.
 */

import { h } from '../core/dom.js';
import * as fmt from '../core/format.js';
import { getState, set } from '../core/store.js';
import { STATE_LABEL, stateClass } from '../core/jobs.js';
import { revealOutput, cancelJob, loadTrackPath } from '../core/actions.js';
import { errorBanner } from '../components/banners.js';
import { modal } from '../components/modal.js';

export function queueView() {
  const state = getState();
  // Analysis-only jobs (the ones the Edit view drives) are not renders and have
  // no output file, so a finished one in this list reads as a phantom edit. The
  // runner may tag them `kind: "analysis"`; if it doesn't, they show as normal
  // rows with an em-dash rather than a fake result.
  const jobs = (state.jobs || []).filter((job) => job.kind !== 'analysis');

  if (state.queueError) {
    return errorBanner('The queue could not be read', state.queueError, {
      onRetry: () => window.location.reload(),
    });
  }

  if (!jobs.length) {
    return h('div.empty', null, [
      h('h3', null, 'Nothing in the queue'),
      h('p', null, 'Every track you render lands here with its real timings.'),
    ]);
  }

  const done = jobs.filter((j) => j.state === 'done');
  const failed = jobs.filter((j) => j.state === 'failed');
  const remaining = jobs.filter((j) => !j.is_terminal);
  const elapsed = done.map((j) => j.result?.elapsed_sec).filter((v) => typeof v === 'number' && v > 0);
  const average = elapsed.length ? elapsed.reduce((a, b) => a + b, 0) / elapsed.length : null;

  return [
    h('div.stat-row', { style: { marginBottom: 'var(--space-24)' } }, [
      statTile('Rendered', String(done.length), null, done.length ? 'is-good' : null),
      statTile('Remaining', String(remaining.length)),
      failed.length ? statTile('Failed', String(failed.length), null, 'is-rough') : null,
      statTile('Avg / track', average ? fmt.clock(average) : fmt.DASH),
    ]),
    ...jobs.map((job) => queueRow(job, state.selectedJobId === job.id)),
  ];
}

function statTile(label, value, sub = null, tone = null) {
  return h('div.stat', { class: tone }, [
    h('span.label', null, label),
    h('span.value', null, value),
    sub ? h('span.sub', null, sub) : null,
  ]);
}

function queueRow(job, selected) {
  const running = !job.is_terminal && job.state !== 'queued';
  const progress = typeof job.progress === 'number' ? job.progress : null;

  return h('div.qrow', {
    class: selected ? 'selected' : null,
    on: { click: () => set({ selectedJobId: selected ? null : job.id }) },
  }, [
    h('span', { class: `qstat w ${stateClass(job.state)}` }, STATE_LABEL[job.state] || job.state),

    h('span.qname', null, [
      fmt.stem(job.track_path || job.filename || ''),
      h('small', null, ` — ${job.template_name || 'Extended Mix'}`),
    ]),

    running
      ? h('span.qbar', null, h('div.prog', { class: progress === null ? 'indeterminate' : null },
          h('i', { style: { width: progress === null ? null : `${Math.round(progress * 100)}%` } })))
      : null,

    trailing(job),
  ]);
}

function trailing(job) {
  if (job.state === 'done' && job.result) {
    return h('span.row', null, [
      h('span.cell-time', null, fmt.clock(job.result.duration_sec)),
      h('button.btn.btn-ghost.btn-sm', {
        type: 'button',
        on: { click: (e) => { e.stopPropagation(); revealOutput(job.result.output_path); } },
      }, 'Reveal'),
      h('button.btn.btn-ghost.btn-sm', {
        type: 'button',
        on: { click: (e) => { e.stopPropagation(); openDetails(job); } },
      }, 'Details'),
    ]);
  }

  if (job.state === 'failed') {
    return h('span.row', null, [
      h('span.cell-time.is-error', null, shortError(job.error)),
      h('button.btn.btn-ghost.btn-sm', {
        type: 'button',
        on: { click: (e) => { e.stopPropagation(); openDetails(job); } },
      }, 'Details'),
    ]);
  }

  if (job.state === 'queued') {
    return h('span.row', null, [
      h('span.cell-time', null, fmt.DASH),
      h('button.btn.btn-ghost.btn-sm', {
        type: 'button',
        on: { click: (e) => { e.stopPropagation(); cancelJob(job.id); } },
      }, 'Remove'),
    ]);
  }

  const eta = fmt.eta(job.eta_sec);
  return h('span.cell-time', null, eta || fmt.DASH);
}

/** Keep the row cell short; the whole message lives in Details. */
function shortError(message) {
  if (!message) return 'failed';
  return message.length > 28 ? `${message.slice(0, 27)}…` : message;
}

/**
 * Job details — the honest post-mortem. `render_log` is persisted precisely so
 * a user can answer "why does this one sound off" a month later.
 */
function openDetails(job) {
  const result = job.result;
  const rows = [];

  rows.push(['Source', job.track_path]);
  rows.push(['Template', job.template_name || '—']);
  rows.push(['State', STATE_LABEL[job.state] || job.state]);
  if (job.error) rows.push(['Error', job.error]);
  if (result) {
    rows.push(['Output', result.output_path]);
    rows.push(['Length', fmt.clock(result.duration_sec)]);
    rows.push(['Loudness', result.lufs === null || result.lufs === undefined ? 'not measured' : `${fmt.num(result.lufs, 1)} LUFS`]);
    rows.push(['True peak', result.peak_dbfs === null || result.peak_dbfs === undefined ? 'not measured' : `${fmt.num(result.peak_dbfs, 1)} dBFS`]);
    rows.push(['Render time', fmt.clock(result.elapsed_sec)]);
    const worst = worstSplice(result.splices);
    if (worst) rows.push(['Roughest seam', `${worst.label} · ${worst.reason || worst.confidence}`]);
  }

  const handle = modal({
    title: fmt.stem(job.track_path || ''),
    body: [
      h('table.spec', null, h('tbody', null, rows.map(([label, value]) => h('tr', null, [
        h('td', null, label),
        h('td', null, String(value ?? '—')),
      ])))),
      result?.render_log
        ? h('pre', {
            class: 'mono-meta',
            style: {
              marginTop: 'var(--space-16)', whiteSpace: 'pre-wrap',
              background: 'var(--bg-deep)', padding: 'var(--space-12)',
              borderRadius: 'var(--radius-md)', maxHeight: 'calc(var(--space-48) * 5)', overflowY: 'auto',
            },
          }, result.render_log)
        : null,
    ],
    actions: [
      job.state === 'failed'
        ? h('button.btn.btn-secondary', {
            type: 'button',
            on: { click: () => { handle.close(); loadTrackPath(job.track_path); } },
          }, 'Open in Edit')
        : null,
      result?.output_path
        ? h('button.btn.btn-secondary', {
            type: 'button',
            on: { click: () => revealOutput(result.output_path) },
          }, 'Reveal')
        : null,
      h('button.btn.btn-ghost', { type: 'button', on: { click: () => handle.close() } }, 'Close'),
    ].filter(Boolean),
  });
}

function worstSplice(splices) {
  if (!splices?.length) return null;
  const rank = { good: 0, warn: 1, bad: 2 };
  return splices.reduce((worst, s) => (rank[s.confidence] ?? 0) > (rank[worst.confidence] ?? 0) ? s : worst, splices[0]);
}
