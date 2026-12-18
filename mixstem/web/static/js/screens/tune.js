/**
 * Tier 2 — TUNE. The same preset, exposed as editable bar counts.
 *
 * The helper line under each field does live math, because "16 bars" is not the
 * number you think in when you're mixing — "42.7 seconds of drums to ride in
 * on" is. At 90 BPM one bar is 2.67 s and the difference between a 16- and a
 * 32-bar intro is 43 seconds of runway; the field cannot show only the bars.
 *
 * Field definitions come from the template's own `params` when the API supplies
 * them. The fallback below is the locked Wedding Extended parameter set, which
 * is a product decision rather than a measurement, so it is safe to hard-code.
 */

import { h } from '../core/dom.js';
import * as fmt from '../core/format.js';
import { getState, currentTemplate } from '../core/store.js';
import { setOverride, setRenderOption, resetOverrides } from '../core/actions.js';
import { field, sliderField } from '../components/fields.js';
import { blockOverrideKey } from '../components/timeline.js';

/** The six locked parameters of the default template. */
export const FALLBACK_PARAMS = [
  { key: 'drums_intro_bars', label: 'Drums intro', unit: 'bars', min: 0, max: 128, step: 4, default: 16 },
  { key: 'bass_build_bars', label: 'Bass build', unit: 'bars', min: 0, max: 64, step: 4, default: 8 },
  { key: 'atmosphere_bars', label: 'Atmosphere', unit: 'bars', min: 0, max: 64, step: 4, default: 8, note: '“other” stem at −6 dB' },
  { key: 'breakdown_reps', label: 'Breakdown ×', unit: 'reps', min: 0, max: 4, step: 1, default: 2, note: 'Bridge looped' },
  { key: 'instrumental_tail_bars', label: 'Instrumental tail', unit: 'bars', min: 0, max: 64, step: 4, default: 16, note: 'Final chorus, vocals muted' },
  { key: 'drums_outro_bars', label: 'Drums outro', unit: 'bars', min: 0, max: 128, step: 4, default: 32, note: 'fades over last 8' },
];

function paramList() {
  const template = currentTemplate();
  return template?.params?.length ? template.params : FALLBACK_PARAMS;
}

/**
 * Current value of a parameter: the user's override, else what the plan
 * actually built (the truth), else the template default.
 */
function valueFor(param) {
  const state = getState();
  if (param.key in state.overrides) return state.overrides[param.key];

  const blocks = state.timeline?.blocks || [];
  const match = blocks.find((block) => blockOverrideKey(block) === param.key);
  if (match) return match.span_bars;

  return param.default ?? 0;
}

/** The loop the drums intro was built from, for "loops the 4-bar cycle @ 1:12". */
function introLoopNote(beatgrid) {
  const blocks = getState().timeline?.blocks || [];
  const intro = blocks.find((block) => blockOverrideKey(block) === 'drums_intro_bars');
  const loop = intro?.loop_from;
  if (!loop) return '';
  const spb = beatgrid?.seconds_per_bar ?? fmt.secondsPerBar(beatgrid?.bpm, beatgrid?.beats_per_bar);
  const at = spb ? ` @ ${fmt.clock(loop.start_bar * spb)}` : '';
  return `loops the ${loop.length_bars}-bar cycle${at}`;
}

function helperFor(param, beatgrid) {
  const spb = beatgrid?.seconds_per_bar ?? fmt.secondsPerBar(beatgrid?.bpm, beatgrid?.beats_per_bar);
  const loopNote = param.key === 'drums_intro_bars' ? introLoopNote(beatgrid) : '';

  return (value) => {
    if (value === null || value === undefined) return { text: 'Enter a number', tone: 'error' };

    if (param.unit === 'reps') {
      const text = value === 0
        ? 'No breakdown extension'
        : `${param.note || 'Looped'} ${value === 1 ? 'once' : `${value}×`}`;
      return { text, tone: '' };
    }

    if (value === 0) return { text: `No ${param.label.toLowerCase()}`, tone: '' };

    const parts = [];
    if (spb) parts.push(fmt.secs(value * spb));
    if (loopNote) parts.push(loopNote);
    else if (param.note) parts.push(param.note);
    else if (param.helper) parts.push(param.helper);

    const offPhrase = value % 4 !== 0;
    return {
      text: offPhrase
        ? `${parts.join(' · ')} — ${value} bars is off-phrase`
        : parts.join(' · '),
      tone: offPhrase ? 'warn' : '',
    };
  };
}

export function tunePanel() {
  const state = getState();
  const beatgrid = state.analysis?.beatgrid || null;
  const params = paramList();

  const fields = params.map((param) => field({
    label: param.label,
    value: valueFor(param),
    unit: param.unit || 'bars',
    min: param.min ?? 0,
    max: param.max ?? 256,
    step: param.step ?? 1,
    helper: helperFor(param, beatgrid),
    tip: param.tip || null,
    onCommit: (value) => setOverride(param.key, value),
  }));

  const loopVariation = sliderField({
    label: 'Loop variation',
    tip: '32 bars of one identical 4-bar loop sounds robotic. This blends in the record\'s own detected drum fills at the interval you set.',
    min: 0,
    max: 1,
    step: 0.01,
    value: state.loopVariation ?? state.settings.loop_variation ?? 0.62,
    readout: (v) => (v <= 0 ? 'never' : v >= 0.999 ? 'every fill' : `fill every ${Math.max(2, Math.round(8 / Math.max(v, 0.08)))}`),
    helper: () => ({ text: 'Higher = more of the record\'s own fills stitched into the loop', tone: '' }),
    onCommit: (v) => setRenderOption('loopVariation', v),
  });

  const crossfade = sliderField({
    label: 'Splice crossfade',
    min: 0,
    max: 80,
    step: 1,
    value: state.crossfadeMs ?? state.settings.crossfade_ms ?? 12,
    readout: (v) => `${Math.round(v)} ms`,
    helper: (v) => (v > 40
      ? { text: 'Above ~40 ms you\'ll hear the seam smear on transients', tone: 'warn' }
      : { text: 'Equal-power crossfade at every splice', tone: '' }),
    onCommit: (v) => setRenderOption('crossfadeMs', Math.round(v)),
  });

  return [
    h('div.field-grid', null, fields),
    h('div.stack-24', {
      style: { display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 'var(--space-32)' },
    }, [loopVariation, crossfade]),
  ];
}

/** The "Reset to <template>" ghost button, shown only once something changed. */
export function resetButton() {
  const state = getState();
  if (!Object.keys(state.overrides).length) return null;
  return h('button.btn.btn-ghost', {
    type: 'button',
    on: { click: resetOverrides },
  }, `Reset to ${state.templateName}`);
}
