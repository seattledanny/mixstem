/**
 * Tier 1 — QUICK. The 90% path: four presets, one click, done.
 *
 * The locked presets and their shapes are product decisions, not measurements,
 * so they are safe to describe without a server round-trip. The *duration*
 * beside them is a measurement, so it only appears once a plan exists for that
 * shape — a preset card never invents "7:24".
 */

import { h } from '../core/dom.js';
import * as fmt from '../core/format.js';
import { getState } from '../core/store.js';
import { setTemplate } from '../core/actions.js';

/**
 * Fallback preset list, used when /api/templates is unavailable.
 * These four and their bar counts are locked (Scoping.md, 2026-07-23).
 */
export const FALLBACK_TEMPLATES = [
  {
    name: 'Wedding Extended',
    is_default: true,
    description: 'Long runway out, short runway in. No drop repeats. Vocal fade on the outro.',
    shape: { intro_bars: 16, outro_bars: 32 },
  },
  {
    name: 'Club Extended',
    description: '32 in, 32 out, breakdown doubled and the final chorus repeated for hype.',
    shape: { intro_bars: 32, outro_bars: 32 },
  },
  {
    name: 'Open Format',
    description: 'Tight mixable windows, no breakdown extension. Built for fast genre-hopping.',
    shape: { intro_bars: 16, outro_bars: 16 },
  },
  {
    name: 'Intro Only',
    description: "Leaves the record's own ending alone. Just gives you something to mix into.",
    shape: { intro_bars: 16, outro_bars: 0 },
  },
];

export function templateList() {
  const { templates } = getState();
  return templates?.length ? templates : FALLBACK_TEMPLATES;
}

function presetCard(template, { selected, durationSec }) {
  const intro = template.shape?.intro_bars;
  const outro = template.shape?.outro_bars;
  const shape = [];
  if (intro !== undefined && outro !== undefined) {
    shape.push(h('b', null, String(intro)), ' in · ', h('b', null, String(outro)), ' out');
    if (durationSec) shape.push(` · ${fmt.clock(durationSec)}`);
  }

  return h('div.preset', {
    role: 'button',
    tabindex: '0',
    'aria-selected': selected ? 'true' : 'false',
    on: {
      click: () => setTemplate(template.name),
      keydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setTemplate(template.name); } },
    },
  }, [
    template.is_default ? h('span.badge-default', null, 'Default') : null,
    h('h4', null, template.name),
    h('p.desc', null, template.description || ''),
    shape.length ? h('div.shape', null, shape) : null,
  ]);
}

export function quickPanel() {
  const state = getState();
  const templates = templateList();

  return h('div.preset-grid', null, templates.map((template) => presetCard(template, {
    selected: template.name === state.templateName,
    // Only the selected template has a real plan behind it, so only it gets a
    // duration. Others show their shape and nothing they haven't computed.
    durationSec: template.name === state.templateName
      ? (state.plan?.estimated_seconds ?? template.shape?.estimated_seconds ?? null)
      : (template.shape?.estimated_seconds ?? null),
  })));
}

/**
 * The shape line ("16 in · 32 out"), robust to both server templates (a ready
 * string plus intro_bars/outro_bars ints) and the object-shaped fallbacks.
 */
export function shapeText(template) {
  if (typeof template.shape === 'string') return template.shape;
  const intro = template.intro_bars ?? template.shape?.intro_bars;
  const outro = template.outro_bars ?? template.shape?.outro_bars;
  return (intro !== undefined && outro !== undefined) ? `${intro} in · ${outro} out` : '';
}

/**
 * Compact horizontal preset selector for the top of the ARRANGE screen. Picking
 * one re-plans (setTemplate → requestPlan) and the timeline below redraws — the
 * whole point of the 2026-07-27 design note. The full-card grid stays in QUICK.
 */
export function presetStrip() {
  const state = getState();
  const templates = templateList();

  return h('div.preset-strip', { role: 'tablist', 'aria-label': 'Preset' },
    templates.map((template) => {
      const selected = template.name === state.templateName;
      const durationSec = selected ? (state.plan?.estimated_seconds ?? null) : null;
      const shape = shapeText(template);
      return h('button.preset-chip', {
        type: 'button',
        role: 'tab',
        'aria-selected': selected ? 'true' : 'false',
        on: { click: () => setTemplate(template.name) },
      }, [
        template.is_default ? h('span.preset-chip-badge', null, 'Default') : null,
        h('span.preset-chip-name', null, template.name),
        h('span.preset-chip-shape', null,
          durationSec ? `${shape} · ${fmt.clock(durationSec)}` : shape),
      ]);
    }));
}
