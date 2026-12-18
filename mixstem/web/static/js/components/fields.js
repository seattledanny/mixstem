/**
 * Form controls · MASTER-SPEC §10.
 *
 * Two rules from the spec are baked in here rather than left to each screen:
 *
 *  1. Validation styling applies on COMMIT (change/blur), not per keystroke —
 *     otherwise a user typing "32" gets a red border after the "3".
 *  2. Helper text updates LIVE. That is the whole point of the TUNE tier: you
 *     type a bar count and immediately see what it means in seconds at this
 *     track's tempo, which is the number that actually matters when mixing.
 *
 * So `helper` may be a function of the current value; it re-runs on input while
 * `onCommit` only fires on commit.
 */

import { h, infoTip } from '../core/dom.js';

/** Normalise a helper spec into {text, tone}. */
function resolveHelper(helper, value) {
  const result = typeof helper === 'function' ? helper(value) : helper;
  if (!result) return { text: '', tone: '' };
  if (typeof result === 'string') return { text: result, tone: '' };
  return { text: result.text || '', tone: result.tone || '' };
}

function applyHelper(node, spec) {
  node.textContent = spec.text;
  node.className = `helper${spec.tone ? ` ${spec.tone}` : ''}`;
}

/**
 * A labelled input with a unit and a live helper line.
 *
 * @param {object} opts
 * @param {string} opts.label
 * @param {string|number} opts.value
 * @param {string} [opts.unit]        e.g. "bars", "reps", "ms"
 * @param {'number'|'text'} [opts.type='number']
 * @param {string|number} [opts.min] [opts.max] [opts.step]
 * @param {string} [opts.placeholder]
 * @param {string|Function} [opts.helper]
 * @param {string} [opts.tip]         ⓘ tooltip text (icon-triggered only, §9)
 * @param {(value:number|string)=>void} [opts.onCommit]
 * @param {(value:number|string)=>void} [opts.onInput]
 * @param {boolean} [opts.disabled]
 */
export function field({
  label, value, unit = '', type = 'number', min, max, step,
  placeholder = '', helper = '', tip = '', onCommit = null, onInput = null, disabled = false,
}) {
  const helperNode = h('div.helper');

  const parse = (raw) => {
    if (type !== 'number') return raw;
    const parsed = parseFloat(raw);
    return Number.isFinite(parsed) ? parsed : null;
  };

  const input = h('input', {
    type,
    value: value === null || value === undefined ? '' : String(value),
    min: min !== undefined ? String(min) : null,
    max: max !== undefined ? String(max) : null,
    step: step !== undefined ? String(step) : null,
    placeholder,
    disabled,
    'aria-label': label,
    on: {
      input: () => {
        const parsed = parse(input.value);
        applyHelper(helperNode, resolveHelper(helper, parsed));
        onInput?.(parsed);
      },
      change: () => commit(),
      keydown: (event) => {
        if (event.key === 'Enter') { event.preventDefault(); commit(); input.blur(); }
        if (event.key === 'Escape') { input.value = String(value ?? ''); input.blur(); }
      },
    },
  });

  const wrap = h('div.field', null, [
    h('label', null, [label, tip ? ' ' : null, tip ? infoTip(tip) : null]),
    h('div.input', null, [input, unit ? h('span.unit', null, unit) : null]),
    helperNode,
  ]);

  function commit() {
    const parsed = parse(input.value);
    if (type === 'number') {
      if (parsed === null) { input.value = String(value ?? ''); wrap.classList.remove('is-error'); return; }
      let clamped = parsed;
      if (min !== undefined) clamped = Math.max(Number(min), clamped);
      if (max !== undefined) clamped = Math.min(Number(max), clamped);
      if (clamped !== parsed) input.value = String(clamped);
      onCommit?.(clamped);
      return;
    }
    onCommit?.(input.value);
  }

  applyHelper(helperNode, resolveHelper(helper, parse(String(value))));
  wrap.setValue = (next) => {
    input.value = next === null || next === undefined ? '' : String(next);
    applyHelper(helperNode, resolveHelper(helper, parse(input.value)));
  };
  wrap.input = input;
  return wrap;
}

/**
 * A slider with a mono readout and a live helper line · §9 Slider.
 *
 * The filled portion is painted through the --slider-pct custom property so the
 * track gradient stays in CSS (tokens) instead of being computed in JS.
 */
export function sliderField({
  label, min = 0, max = 1, step = 0.01, value = 0,
  readout = (v) => String(v), helper = '', tip = '', onInput = null, onCommit = null, disabled = false,
}) {
  const helperNode = h('div.helper');
  const readoutNode = h('span.cell-time.readout');

  const input = h('input.slider', {
    type: 'range',
    min: String(min),
    max: String(max),
    step: String(step),
    value: String(value),
    disabled,
    'aria-label': label,
    on: {
      input: () => { paint(); onInput?.(current()); },
      change: () => onCommit?.(current()),
    },
  });

  const current = () => parseFloat(input.value);

  function paint() {
    const v = current();
    const pct = ((v - min) / (max - min)) * 100;
    input.style.setProperty('--slider-pct', `${pct}%`);
    readoutNode.textContent = readout(v);
    applyHelper(helperNode, resolveHelper(helper, v));
  }

  const wrap = h('div.field', null, [
    h('label', null, [label, tip ? ' ' : null, tip ? infoTip(tip) : null]),
    h('div.slider-row', null, [input, readoutNode]),
    helperNode,
  ]);

  paint();
  wrap.setValue = (next) => { input.value = String(next); paint(); };
  wrap.input = input;
  return wrap;
}
