/**
 * Settings modal — a thin editor over the Settings dataclass in config.py.
 *
 * Only the fields a DJ actually reaches for. Everything is sent as a partial
 * patch to POST /api/settings; the server owns clamping (Settings.clamped()),
 * so this form validates for legibility, not safety.
 */

import { h } from '../core/dom.js';
import * as fmt from '../core/format.js';
import { api } from '../core/api.js';
import { getState, set } from '../core/store.js';
import { modal } from './modal.js';
import { toast, toastError } from './toast.js';
import { field, sliderField } from './fields.js';

const FORMATS = [
  ['aiff', 'AIFF · what edit shops ship, fastest for Serato to analyse'],
  ['wav', 'WAV · same audio, wider compatibility'],
  ['flac', 'FLAC · lossless, half the size, slower to load'],
  ['mp3', 'MP3 320 · smallest, lossy'],
];

export function openSettings() {
  const state = getState();
  const settings = { ...state.settings };
  const patch = {};

  const track = (key) => (value) => { patch[key] = value; settings[key] = value; };

  const outputDir = field({
    label: 'Output folder',
    value: settings.output_dir || '',
    type: 'text',
    unit: '',
    placeholder: '~/Music/MixStem Edits',
    helper: 'Where finished edits land. Leave empty for the default.',
    onCommit: (value) => track('output_dir')(value || null),
  });

  const formatSelect = h('select.lib-search', {
    'aria-label': 'Output format',
    on: { change: (e) => track('output_format')(e.target.value) },
  }, FORMATS.map(([value, label]) => h('option', { value, selected: settings.output_format === value }, label)));

  const keepStems = h('label.field-check', null, [
    h('input', {
      type: 'checkbox',
      checked: !!settings.keep_stems,
      on: { change: (e) => track('keep_stems')(e.target.checked) },
    }),
    'Keep separated stems after rendering',
  ]);

  const keepStemsHelper = h('div.helper', {
    style: { color: 'var(--text-dim)', fontSize: 'var(--type-pill)', marginTop: 'var(--space-4)' },
  }, 'Stems are an intermediate — four files per track, hundreds of MB. Off by default; edits are what MixStem keeps.');

  const crossfade = sliderField({
    label: 'Splice crossfade',
    min: 0,
    max: 80,
    step: 1,
    value: settings.crossfade_ms ?? 12,
    readout: (v) => `${v} ms`,
    helper: (v) => (v > 40
      ? { text: 'Above ~40 ms you\'ll hear the seam smear on transients', tone: 'warn' }
      : { text: 'Equal-power crossfade applied at every splice', tone: '' }),
    onInput: (v) => track('crossfade_ms')(Math.round(v)),
  });

  const loopVariation = sliderField({
    label: 'Loop variation',
    min: 0,
    max: 1,
    step: 0.01,
    value: settings.loop_variation ?? 0.62,
    readout: (v) => (v <= 0 ? 'never' : v >= 0.999 ? 'every fill' : `fill every ${Math.max(2, Math.round(8 / Math.max(v, 0.08)))}`),
    helper: () => ({ text: 'Higher = more of the record\'s own fills stitched into the loop', tone: '' }),
    onInput: (v) => track('loop_variation')(v),
  });

  const lufs = field({
    label: 'Loudness target',
    value: settings.target_lufs ?? -14,
    unit: 'LUFS',
    step: '0.5',
    helper: 'Integrated loudness of the finished edit.',
    onCommit: (value) => track('target_lufs')(value),
  });

  const stemCacheLine = h('p', { class: 'mono-meta', style: { marginTop: 'var(--space-16)' } },
    `Stem cache cap · ${fmt.num(settings.keep_stems_max_gb ?? 20, 0)} GB`);

  const handle = modal({
    title: 'Settings',
    body: [
      h('div.field-grid', null, [outputDir, lufs]),
      h('div.field.stack-16', null, [h('label', null, 'Output format'), formatSelect]),
      h('div.stack-16', null, [keepStems, keepStemsHelper]),
      h('div.field-grid.stack-24', null, [loopVariation, crossfade]),
      stemCacheLine,
    ],
    actions: [
      h('button.btn.btn-ghost', { type: 'button', on: { click: () => handle.close() } }, 'Cancel'),
      h('button.btn.btn-primary', { type: 'button', on: { click: save } }, 'Save'),
    ],
  });

  async function save() {
    if (!Object.keys(patch).length) { handle.close(); return; }
    try {
      const result = await api.saveSettings(patch);
      set({ settings: result?.settings || { ...state.settings, ...patch } });
      toast('Settings saved');
      handle.close();
    } catch (err) {
      toastError(err.message || 'Settings could not be saved.');
    }
  }

  return handle;
}
