/**
 * Presets view — the four locked templates plus whatever the user has saved
 * into the `arrangements` table, and a list of recent edits.
 *
 * Not in the original 8 mockup screens as a full layout, but the topbar's third
 * tab points here, so it gets a real surface rather than a dead tab. Everything
 * on it reuses existing component vocabulary — no new patterns invented.
 */

import { h } from '../core/dom.js';
import * as fmt from '../core/format.js';
import { getState, set } from '../core/store.js';
import { api, ApiError } from '../core/api.js';
import { setTemplate, setView, revealOutput } from '../core/actions.js';
import { templateList } from './quick.js';
import { confirmModal } from '../components/modal.js';
import { toast, toastError } from '../components/toast.js';

let loaded = false;

/** Fetch saved presets + recent edits once per session, lazily. */
export async function ensurePresetsLoaded() {
  if (loaded) return;
  loaded = true;
  const [presets, edits] = await Promise.allSettled([api.presets(), api.edits()]);
  set({
    savedPresets: presets.status === 'fulfilled'
      ? (presets.value?.arrangements || presets.value?.presets || [])
      : [],
    edits: edits.status === 'fulfilled' ? (edits.value?.edits || []) : [],
  });
}

export function presetsView() {
  const state = getState();

  return [
    h('div.section-head', null, [
      h('span.eyebrow', null, 'Built-in templates'),
      h('span.mono-meta', null, 'locked shapes'),
    ]),
    h('div.preset-grid', null, templateList().map((template) => h('div.preset', {
      role: 'button',
      tabindex: '0',
      'aria-selected': template.name === state.templateName ? 'true' : 'false',
      on: { click: () => { setTemplate(template.name); setView('edit'); } },
    }, [
      template.is_default ? h('span.badge-default', null, 'Default') : null,
      h('h4', null, template.name),
      h('p.desc', null, template.description || ''),
      template.shape
        ? h('div.shape', null, [
            h('b', null, String(template.shape.intro_bars ?? '—')), ' in · ',
            h('b', null, String(template.shape.outro_bars ?? '—')), ' out',
          ])
        : null,
    ]))),

    h('div.divider'),

    h('div.section-head', null, [h('span.eyebrow', null, 'Your saved arrangements')]),
    state.savedPresets.length
      ? state.savedPresets.map(savedRow)
      : h('div.empty', null, [
          h('h3', null, 'No saved arrangements yet'),
          h('p', null, 'Change some bar counts in TUNE, then “Save as preset…”.'),
        ]),

    h('div.divider'),

    h('div.section-head', null, [h('span.eyebrow', null, 'Recent edits')]),
    state.edits.length
      ? state.edits.map(editRow)
      : h('div.empty', null, [
          h('h3', null, 'No edits yet'),
          h('p', null, 'Everything MixStem renders is logged here with its plan.'),
        ]),
  ];
}

function savedRow(preset) {
  return h('div.qrow', null, [
    h('span.qname', null, [
      preset.name,
      preset.based_on ? h('small', null, ` — based on ${preset.based_on}`) : null,
    ]),
    h('span.cell-time', null, paramSummary(preset.params)),
    h('button.btn.btn-ghost.btn-sm', {
      type: 'button',
      on: { click: () => { setTemplate(preset.name); setView('edit'); } },
    }, 'Use'),
    h('button.btn.btn-ghost.btn-sm', {
      type: 'button',
      on: { click: () => removePreset(preset) },
    }, 'Delete'),
  ]);
}

function paramSummary(params) {
  if (!params || typeof params !== 'object') return fmt.DASH;
  const intro = params.drums_intro_bars;
  const outro = params.drums_outro_bars;
  if (intro === undefined && outro === undefined) return `${Object.keys(params).length} changes`;
  return `${intro ?? '—'} in / ${outro ?? '—'} out`;
}

function editRow(edit) {
  return h('div.qrow', null, [
    h('span.qname', null, [
      fmt.basename(edit.output_path),
      edit.template ? h('small', null, ` — ${edit.template}`) : null,
    ]),
    h('span.cell-time', null, fmt.clock(edit.duration_sec)),
    h('button.btn.btn-ghost.btn-sm', {
      type: 'button',
      on: { click: () => revealOutput(edit.output_path) },
    }, 'Reveal'),
  ]);
}

function removePreset(preset) {
  confirmModal({
    title: `Delete “${preset.name}”?`,
    message: 'The arrangement is removed from your saved presets. Edits already rendered with it are untouched.',
    confirmLabel: 'Delete',
    danger: true,
    onConfirm: async () => {
      try {
        await api.deletePreset(preset.name);
        set({ savedPresets: getState().savedPresets.filter((p) => p.name !== preset.name) });
        toast('Preset deleted');
      } catch (err) {
        toastError(err instanceof ApiError && err.isMissing
          ? 'Deleting presets is not available in this build.'
          : err.message);
      }
    },
  });
}
