/**
 * Failure banners · mockup §7 / MASTER-SPEC §11.
 *
 * The product rule: some records genuinely resist a seamless extension, and
 * MixStem says so plainly and offers the named fallback rather than rendering
 * something that falls apart at a venue. So a banner is never decorative — it
 * always carries `suggested_fallback` from the AnalysisWarning, and for the
 * blocking codes it carries the buttons that act on it.
 *
 * WarningCode → banner is 1:1 by design (contracts.py: "do not invent a fifth
 * code without adding the banner to the mockup first"). An unknown code still
 * renders, with the raw message, rather than being swallowed.
 */

import { h } from '../core/dom.js';

/** Titles are written for the banner, in product voice, present tense. */
const TITLES = {
  tempo_drift: 'Tempo drifts across this record',
  no_clean_loop: 'No clean drum cycle found',
  short_section: 'A section is shorter than the template expects',
  low_confidence: 'The beatgrid is not confident',
};

/**
 * Actions offered per code. `id` is passed back to the host screen, which owns
 * what actually happens — a banner does not mutate app state itself.
 */
const ACTIONS = {
  tempo_drift: [
    { id: 'per_section_grids', label: 'Use per-section grids', kind: 'danger' },
    { id: 'skip', label: 'Skip track', kind: 'ghost' },
  ],
  low_confidence: [
    { id: 'reanalyse', label: 'Re-analyse', kind: 'ghost' },
  ],
};

function actionButton(action, onAction) {
  const classes = action.kind === 'ghost'
    ? 'btn btn-ghost btn-sm'
    : action.kind === 'danger'
      ? 'btn btn-secondary btn-sm btn-danger'
      : 'btn btn-secondary btn-sm';
  return h('button', {
    type: 'button',
    class: classes,
    on: { click: () => onAction?.(action.id) },
  }, action.label);
}

/**
 * @param {object} warning   AnalysisWarning.to_dict()
 * @param {object} [opts]
 * @param {(actionId:string)=>void} [opts.onAction]
 * @param {(warning:object)=>void}  [opts.onDismiss]  omit to hide the ×
 */
export function banner(warning, { onAction = null, onDismiss = null } = {}) {
  const blocking = warning.severity === 'error';
  const actions = blocking || warning.code === 'low_confidence' ? (ACTIONS[warning.code] || []) : [];

  const body = [warning.message];
  if (warning.suggested_fallback) {
    body.push(' ', h('span', { style: { color: 'var(--text)' } }, warning.suggested_fallback));
  }

  return h('div.banner', { class: blocking ? null : 'warm', role: blocking ? 'alert' : 'status' }, [
    h('div.b-main', null, [
      h('div.b-title', null, TITLES[warning.code] || 'MixStem hit a limit'),
      h('div.b-body', null, [
        ...body,
        actions.length
          ? h('div.b-actions', null, actions.map((a) => actionButton(a, onAction)))
          : null,
      ]),
    ]),
    onDismiss && !blocking
      ? h('button.b-dismiss', {
          type: 'button',
          'aria-label': 'Dismiss',
          on: { click: () => onDismiss(warning) },
        }, '×')
      : null,
  ]);
}

/** Render a whole warning list. Blocking banners sort first. */
export function bannerList(warnings, opts = {}) {
  if (!warnings?.length) return null;
  const sorted = [...warnings].sort((a, b) => (a.severity === 'error' ? -1 : 0) - (b.severity === 'error' ? -1 : 0));
  return sorted.map((w) => banner(w, opts));
}

/**
 * A plain error banner for things that aren't AnalysisWarnings — a dead API, a
 * failed upload. Same §11 treatment so failures read consistently.
 */
export function errorBanner(title, message, { onRetry = null, onDismiss = null } = {}) {
  return h('div.banner', { role: 'alert' }, [
    h('div.b-main', null, [
      h('div.b-title', null, title),
      h('div.b-body', null, [
        message,
        onRetry
          ? h('div.b-actions', null, [
              h('button.btn.btn-secondary.btn-sm.btn-danger', { type: 'button', on: { click: onRetry } }, 'Retry'),
            ])
          : null,
      ]),
    ]),
    onDismiss
      ? h('button.b-dismiss', { type: 'button', 'aria-label': 'Dismiss', on: { click: onDismiss } }, '×')
      : null,
  ]);
}
